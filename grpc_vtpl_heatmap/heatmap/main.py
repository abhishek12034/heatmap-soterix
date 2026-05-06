import sys

sys.dont_write_bytecode = True
import os

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "stubs")))
import grpc
from concurrent import futures
from heatmap.config.logging_config import (
    setup_logging,
)  # Import the centralized logging config
from heatmap.grpc_server.heatmap_service import HeatMapService

# Now, import the necessary module
from heatmap.stubs import heat_map_server_pb2_grpc


def serve():
    logger = setup_logging()  # Setup logging once at the start
    # Pass options to grpc.server during its initialization
    options = [
        ("grpc.max_send_message_length", 100 * 1024 * 1024),  # 100 MB
        ("grpc.max_receive_message_length", 100 * 1024 * 1024),  # 100 MB
    ]
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10), options=options)

    heat_map_server_pb2_grpc.add_HeatMapServerServicer_to_server(
        HeatMapService(), server
    )
    port = os.getenv("GRPC_SERVER_PORT", "2533")

    server.add_insecure_port(f"[::]:{port}")

    print(f"Server is running on port {port}...")

    server.start()

    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Server is shutting down...")


def main():
    serve()
