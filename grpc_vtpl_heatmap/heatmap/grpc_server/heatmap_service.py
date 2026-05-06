import os
from pymongo import MongoClient
from heatmap.stubs import heat_map_server_pb2_grpc, heat_map_server_pb2
from heatmap.config.logging_config import setup_logging
from heatmap.image_algorithm.heatmap_test_20 import (
    get_multi_color_heatmap_and_alpha_img_on_trackIDs,
)
import os
from dotenv import load_dotenv
import grpc
import numpy as np
from heatmap.grpc_server.contants import CategoryEnum, AttributeEnum
from configparser import ConfigParser

config = ConfigParser()
# Load .env file
load_dotenv()
logger = setup_logging()

config_file_name = os.path.join(
    os.path.join(os.path.join(os.getcwd(), "heatmap"), "config"),
    "vtpl_heatmap_config.conf",
)

if os.path.exists(config_file_name):
    config.read(config_file_name)
    logger.info("Using configuration from config file")
else:
    logger.info("Config file not found, using environment variables")
MEDIA_FOLDER = "media"


def get_config_value(section, key, env_var):
    if config.has_option(section, key):
        return config.get(section, key)
    value = os.getenv(env_var)
    if value is None:
        raise ValueError(f"Missing required configuration: {key} (env: {env_var})")
    return value


MONGO_CONFIG = {
    "hosts": get_config_value(
        "MongoDB", "REPLICA_SET_OR_SINGLE_HOSTS", "REPLICA_SET_OR_SINGLE_HOSTS"
    ).split(","),
    "replicaSet": get_config_value("MongoDB", "REPLICA_SET_NAME", "REPLICA_SET_NAME"),
    "port": int(get_config_value("MongoDB", "PORT", "PORT")),
    "username": get_config_value("MongoDB", "USERNAME", "USERNAME"),
    "authSource": get_config_value("MongoDB", "AUTH_SOURCE", "AUTH_SOURCE"),
    "password": get_config_value("MongoDB", "PASSWORD", "PASSWORD"),
    "authMechanism": get_config_value("MongoDB", "AUTH_MECHANISM", "AUTH_MECHANISM"),
    "writeConcern": get_config_value("MongoDB", "WRITE_CONCERN", "WRITE_CONCERN"),
    "readPreference": get_config_value("MongoDB", "READ_PREFERENCE", "READ_PREFERENCE"),
    "timeout": int(get_config_value("MongoDB", "TIMEOUT", "TIMEOUT")),
}

IS_IMAGE_MATRIX_REQUIRED = get_config_value(
    "Settings", "IS_IMAGE_MATRIX_REQUIRED", "IS_IMAGE_MATRIX_REQUIRED"
)
IS_IMAGE_BYTES_REQUIRED = get_config_value(
    "Settings", "IS_IMAGE_BYTES_REQUIRED", "IS_IMAGE_BYTES_REQUIRED"
)

# Fetching MONGO_MODE value
MONGO_MODE = get_config_value("Settings", "MONGO_MODE", "MONGO_MODE")

db_name = get_config_value("MongoDB", "DB_NAME", "DB_NAME")

logger.info(
    f"IS_IMAGE_MATRIX_REQUIRED {IS_IMAGE_MATRIX_REQUIRED} and IS_IMAGE_BYTES_REQUIRED is {IS_IMAGE_BYTES_REQUIRED}"
)
logger.info(f"Connecting in {MONGO_MODE} mode.")


# MongoDB Client Setup
def connect_to_mongo():
    """Initialize MongoDB connection."""
    try:
        # Build the MongoDB connection string based on HWE mode
        if MONGO_MODE == "replica":
            logger.info(f"Replica Set Mongo is in use")

            hosts = ",".join(
                [f"{host}:{MONGO_CONFIG['port']}" for host in MONGO_CONFIG["hosts"]]
            )
            # Connect to replica set
            client = MongoClient(
                f"mongodb://{hosts}/",
                username=MONGO_CONFIG["username"],
                password=MONGO_CONFIG["password"],
                authSource=MONGO_CONFIG["authSource"],
                authMechanism=MONGO_CONFIG["authMechanism"],
                replicaSet=MONGO_CONFIG["replicaSet"],
                w=MONGO_CONFIG["writeConcern"],
                readPreference=MONGO_CONFIG["readPreference"],
                serverSelectionTimeoutMS=MONGO_CONFIG["timeout"],
            )

        elif MONGO_MODE == "single":
            logger.info(f"Single Mongo is in use")
            # Connect to a single MongoDB instance (not a replica set)
            client = MongoClient(
                f"mongodb://{MONGO_CONFIG['hosts'][0]}:{MONGO_CONFIG['port']}/",
                username=MONGO_CONFIG["username"],
                password=MONGO_CONFIG["password"],
                authSource=MONGO_CONFIG["authSource"],
                authMechanism=MONGO_CONFIG["authMechanism"],
                w=MONGO_CONFIG["writeConcern"],
                readPreference=MONGO_CONFIG["readPreference"],
                serverSelectionTimeoutMS=MONGO_CONFIG["timeout"],
            )

        else:
            logger.error(
                "Invalid value for HWE in config file. Must be 'replica' or 'single'."
            )
            raise ValueError(
                "Invalid value for HWE in config file. Must be 'replica' or 'single'."
            )

        # Test connection by pinging the server
        client.admin.command("ping")
        logger.info("Successfully connected to MongoDB!")
        return client
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")
        raise


client = connect_to_mongo()


def construct_mongo_query(heatmap_desc, category, channel_id, start_time, end_time):
    """Construct a MongoDB query dynamically based on request fields."""

    query = {"metaAttributeEvent.channelId": channel_id}

    if heatmap_desc.gender:
        query["metaAttributeEvent.sex"] = heatmap_desc.gender
    if heatmap_desc.clothing_top:
        query["metaAttributeEvent.topType"] = heatmap_desc.clothing_top
    if heatmap_desc.clothing_top_color:
        query["metaAttributeEvent.topColor"] = {
            "$in": list(heatmap_desc.clothing_top_color)
        }
    if heatmap_desc.clothing_bottom:
        query["metaAttributeEvent.bottomType"] = heatmap_desc.clothing_bottom
    if heatmap_desc.clothing_bottom_color:
        query["metaAttributeEvent.bottomColor"] = {
            "$in": list(heatmap_desc.clothing_bottom_color)
        }
    if heatmap_desc.attribute:
        if AttributeEnum.BAG.value in heatmap_desc.attribute:
            query["metaAttributeEvent.presenceOfBag"] = "yes"
        if AttributeEnum.HAT.value in heatmap_desc.attribute:
            query["metaAttributeEvent.presenceOfHeadDress"] = "yes"
    if heatmap_desc.vehicle_type:
        query["metaAttributeEvent.vehicleType"] = {
            "$in": list(heatmap_desc.vehicle_type)
        }
    if heatmap_desc.vehicle_color:
        query["metaAttributeEvent.vehicleColor"] = {
            "$in": list(heatmap_desc.vehicle_color)
        }
    if category:
        if category == CategoryEnum.PERSON.name:
            query["metaAttributeEvent.objectType"] = CategoryEnum.PERSON.value
        elif category == CategoryEnum.VEHICLE.name:
            query["metaAttributeEvent.objectType"] = CategoryEnum.VEHICLE.value
    # Filter by event time range using startTimeStamp and endTimeStamp
    if start_time and end_time:
        query["eventDetails.startTimeStamp"] = {
            "$gte": start_time  # start_time must be greater than or equal to startTimeStamp
        }
        query["eventDetails.endTimeStamp"] = {
            "$lte": end_time  # end_time must be less than or equal to endTimeStamp
        }

    logger.info(f"Constructed MongoDB query: {query}")
    return query


class HeatMapService(heat_map_server_pb2_grpc.HeatMapServerServicer):
    def __init__(self):
        self.db = client[db_name]  # Replace with your database name
        self.collection = self.db["attributeEvents_1"]

    def getHeatMapData(self, request, context):
        # Extract fields from the request at the beginning
        heatmap_request_model = request.heatmap_request_model
        heatmap_desc = heatmap_request_model.heatmap_description

        site_id = heatmap_request_model.site_id
        category = heatmap_request_model.category
        channel_id = heatmap_request_model.channel_id

        collection_name = (
            f"attributeEvents_{site_id}"  # Dynamically build the collection name
        )
        self.collection = self.db[collection_name]

        logger.info(f"Processing getHeatMapData request.")

        # Extract zone points list
        zone_points_list = [
            [point.y, point.x]
            for zone in heatmap_request_model.heatmap_zone
            for point in zone.zone_points
        ]

        logger.info(f"Zone Points  {zone_points_list}")

        query = construct_mongo_query(
            heatmap_desc,
            category,
            channel_id,
            heatmap_request_model.start_time,
            heatmap_request_model.end_time,
        )
        logger.info(f"Constructed MongoDB query: {query}")

        try:
            results = self.collection.find(
                query,
                {
                    "metaAttributeEvent.trackId": 1,
                    "metaAttributeEvent.objectType": 1,
                    "_id": 0,
                },
            )
            documents = list(results)
            logger.info(f"Found {len(documents)} matching documents.")

            # Initialize a dictionary to ensure unique trackId mapping
            unique_track_map = {}
            for doc in documents:
                meta = doc.get("metaAttributeEvent", {})
                track_id = meta.get("trackId")
                object_type = meta.get("objectType")

                if track_id is None or object_type is None:
                    # Log if trackId or objectType is missing
                    logger.warning(f"Missing trackId or objectType in document: {doc}")
                    continue

                # Ensure trackId is unique and map it to the corresponding objectType
                unique_track_map[track_id] = object_type
            track_id_and_object_type = [
                [track_id, object_type]
                for track_id, object_type in unique_track_map.items()
            ]
            logger.info(
                f"All Track Ids: {track_id_and_object_type} and Length is {len(track_id_and_object_type)}"
            )
        except Exception as e:
            logger.error(f"Failed to query MongoDB: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details("Failed to query MongoDB.")
            return heat_map_server_pb2.HeatMapResponse(error_code=1)
        in_target_type = 0
        if category == CategoryEnum.PERSON.name:
            in_target_type = 1
        elif category == CategoryEnum.VEHICLE.name:
            in_target_type = 2
        else:
            in_target_type = -1
        logger.info(f"Target Type {in_target_type}")
        # Process images
        try:
            alpha_img, heatmap_img, alpha_img_bytes, heatmap_img_bytes = (
                get_multi_color_heatmap_and_alpha_img_on_trackIDs(
                    in_id_list=track_id_and_object_type,
                    vn_mongo_client=client,
                    in_target_type=in_target_type,
                    ms_to_seperate_obj=300000,
                    in_timeStamp_min=heatmap_request_model.start_time,
                    in_timeStamp_max=heatmap_request_model.end_time,
                    in_siteId=site_id,
                    in_channelId=channel_id,
                    in_polygon_rc_pt_list=zone_points_list,
                    in_ms_th_dwell_time=heatmap_request_model.dwell_time * 1000,
                    poly_ref_ht=heatmap_request_model.heatmap_zone[0].ref_height,
                    poly_ref_wd=heatmap_request_model.heatmap_zone[0].ref_width,
                    im_ref_ht=heatmap_request_model.heatmap_zone[0].ref_height,
                    im_ref_wd=heatmap_request_model.heatmap_zone[0].ref_width,
                    in_data_test_flag=False,  # Define this flag if needed
                    color_scheme_available_flag=(
                        False if heatmap_request_model.heatmap_color_code else True
                    ),
                    color_scheme=2,  # Fixed value for color scheme
                    color_hex=(
                        heatmap_request_model.heatmap_color_code
                        if heatmap_request_model.heatmap_color_code
                        else "#FF0000"
                    ),
                    thickness_cntrl=0.5,
                    jpg_heatmap_img_path="",
                    jpg_alpha_img_path="",
                    in_print_flag=False,  # Define this flag if needed
                )
            )

            alpha_matrix_array = np.array(alpha_img.flatten())
            rgb_matrix_array = np.array(heatmap_img.flatten())
            logger.info(f"Image processing completed successfully")
        except Exception as e:
            logger.error(f"Image processing failed: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details("Image processing failed.")
            return heat_map_server_pb2.HeatMapResponse(error_code=2)

        # Construct response
        response_model = heat_map_server_pb2.HeatMapResponseModel(
            job_id=heatmap_request_model.job_id,
            site_id=site_id,
            channel_id=channel_id,
            ref_width=heatmap_request_model.heatmap_zone[0].ref_width,
            ref_height=heatmap_request_model.heatmap_zone[0].ref_height,
        )

        if IS_IMAGE_BYTES_REQUIRED == "true":
            response_model.alpha_image = alpha_img_bytes
            response_model.rgb_image = heatmap_img_bytes

        if IS_IMAGE_MATRIX_REQUIRED == "true":
            response_model.alpha_matrix = alpha_matrix_array
            response_model.rgb_matrix = rgb_matrix_array

        response = heat_map_server_pb2.HeatMapResponse(
            error_code=0,  # Success
            heatmap_response_model=response_model,
        )

        logger.info(f"Response constructed successfully.")
        return response
