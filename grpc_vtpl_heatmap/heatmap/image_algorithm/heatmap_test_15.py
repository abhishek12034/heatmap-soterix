#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pymongo
import pandas as pd
import numpy as np
from operator import itemgetter
import cv2 as cv
from bson import Int64
from heatmap.config.logging_config import setup_logging

logger = setup_logging()
# conn = pymongo.MongoClient('mongodb://root:root@central1234@172.16.1.237:27017/')
# db = conn['admin']
# coll = db['config']
# https://stackoverflow.com/questions/59478962/how-to-convert-a-grayscale-image-to-heatmap-image-with-python-opencv

# Assumptions:
#    1. If a track_id doesn't have coordinate in pva for more than ms_to_seperate_obj = 300000ms = 5min
#       then considered as a seperate track id
#    2. For two consecutive instances of a seperated track_id as in Assumption-1 position is considered as the
#       older position


# In[2]:


def chek_in_polygon(p_list, poly_ref_ht, poly_ref_wd, pt_r, pt_c, pt_ref_ht, pt_ref_wd):
    on_poly_flag = True
    b_arr = []

    for i_cnt in range(len(p_list)):

        b_arr.append([[p_list[i_cnt][0] / poly_ref_ht, p_list[i_cnt][1] / poly_ref_wd]])
    b_arr_np = np.array(b_arr, dtype=np.float32)

    pt_test = (pt_r / pt_ref_ht, pt_c / pt_ref_wd)

    if cv.pointPolygonTest(b_arr_np, pt_test, False) < -0.5:
        on_poly_flag = False

    return on_poly_flag


# In[3]:


def get_heatmap_points(
    in_id_list,
    in_target_type,
    ms_to_seperate_obj,
    in_timeStamp_min,
    in_timeStamp_max,
    in_siteId,
    in_channelId,
    in_vn_pva_collec,
    in_polygon_rc_pt_list,
    in_ms_th_dwell_time,
    poly_ref_ht,
    poly_ref_wd,
    in_print_flag,
    in_test_flag,
):

    list_valid_pt = []
    sum_band_wd = 0.0
    cnt_band_wd = 0

    obj_count = 0
    # Start
    in_id_list_str = []
    for i_cnt in range(len(in_id_list)):
        in_id_list_str.append(str(in_id_list[i_cnt]))

    in_id_list_str = list(set(in_id_list_str))

    in_id_list = []
    for i_cnt in range(len(in_id_list_str)):
        in_id_list.append(eval(in_id_list_str[i_cnt]))

    for in_target_id_obj in in_id_list:
        in_target_id = in_target_id_obj[0]
        in_target_id_type = in_target_id_obj[1]

        if in_print_flag:
            obj_count += 1
            print(
                "For ",
                obj_count,
                "  out of  ",
                len(in_id_list),
                "  Processed id = ",
                in_target_id_obj,
            )

        if in_target_type == -1:
            cond_str = {
                "timeStamp": {
                    "$gte": Int64(in_timeStamp_min),
                    "$lte": Int64(in_timeStamp_max),
                },
                "siteId": Int64(in_siteId),
                "channelId": Int64(in_channelId),
                "objectList": {"$elemMatch": {"i": Int64(in_target_id)}},
            }
        else:
            cond_str = {
                "timeStamp": {
                    "$gte": Int64(in_timeStamp_min),
                    "$lte": Int64(in_timeStamp_max),
                },
                "siteId": Int64(in_siteId),
                "channelId": Int64(in_channelId),
                "objectList": {
                    "$elemMatch": {"i": Int64(in_target_id), "t": Int64(in_target_type)}
                },
            }

        id_pva_details_list = list(in_vn_pva_collec.find(cond_str))

        # if in_print_flag:
        # print("condition = ", cond_str)
        # print("id_list = ", id_pva_details_list)

        mv_coord_list = []

        for pva_obj in id_pva_details_list:
            for ele in pva_obj["objectList"]:
                # print("at 2-1", ele["i"], in_target_id, ele["t"], in_target_type)
                if ele["i"] == in_target_id and ele["t"] == in_target_id_type:
                    trk_obj = {}
                    trk_obj["timeStamp"] = pva_obj["timeStamp"]
                    trk_obj["refWd"] = pva_obj["refWidth"]
                    trk_obj["refHt"] = pva_obj["refHeight"]
                    x = ele["x"]
                    y = ele["y"]
                    w = ele["w"]
                    h = ele["h"]
                    trk_obj["epoc_r"] = y + h
                    trk_obj["epoc_c"] = x + w / 2
                    trk_obj["obj_rel_wd"] = ele["w"] / pva_obj["refWidth"]
                    # print("at 2-2")

                    mv_coord_list.append(trk_obj)
        # end
        mv_coord_list = sorted(mv_coord_list, key=itemgetter("timeStamp"))

        mv_ind_obj = []
        st_flag = True

        for i_cnt in range(len(mv_coord_list)):
            if st_flag:
                mv_new_obj = []
                mv_new_obj.append(mv_coord_list[i_cnt])
                st_flag = False
            else:
                if mv_coord_list[i_cnt]["timeStamp"] > prev_ts + ms_to_seperate_obj:
                    mv_ind_obj.append(mv_new_obj)
                    mv_new_obj = []

                mv_new_obj.append(mv_coord_list[i_cnt])

                if i_cnt == len(mv_coord_list) - 1:
                    mv_ind_obj.append(mv_new_obj)

            prev_ts = mv_coord_list[i_cnt]["timeStamp"]

        for ind_id_obj in range(len(mv_ind_obj)):
            st_flag = True
            st_time = 0
            ms_accum_time = 0
            pt_in_zone_list = []
            sum_pt_wd = 0.0
            cnt_pt_wd = 0

            for inst_cnt in range(len(mv_ind_obj[ind_id_obj])):

                inst = mv_ind_obj[ind_id_obj][inst_cnt]
                pt_r = inst["epoc_r"]
                pt_c = inst["epoc_c"]
                pt_ref_ht = inst["refHt"]
                pt_ref_wd = inst["refWd"]
                obj_rel_wd = inst["obj_rel_wd"]
                in_zone_flag = chek_in_polygon(
                    in_polygon_rc_pt_list,
                    poly_ref_ht,
                    poly_ref_wd,
                    pt_r,
                    pt_c,
                    pt_ref_ht,
                    pt_ref_wd,
                )

                # SPC test
                if in_test_flag:
                    in_zone_flag = True

                if in_zone_flag:
                    pt_in_zone_list.append([pt_r / pt_ref_ht, pt_c / pt_ref_wd])
                    sum_pt_wd += obj_rel_wd
                    cnt_pt_wd += 1

                    if st_flag:
                        st_time = inst["timeStamp"]
                        st_flag = False
                    elif inst_cnt == len(mv_ind_obj[ind_id_obj]) - 1:
                        ms_accum_time += inst["timeStamp"] - st_time
                        st_flag = True
                else:
                    if not st_flag:
                        ms_accum_time += inst["timeStamp"] - st_time
                        st_flag = True

            # if in_print_flag:
            #     print(in_target_id, ind_id_obj, cnt_pt_wd, ms_accum_time)

            if ms_accum_time >= in_ms_th_dwell_time:
                list_valid_pt.extend(pt_in_zone_list)
                sum_band_wd += sum_pt_wd
                cnt_band_wd += cnt_pt_wd

    # if in_print_flag:
    #     print(list_valid_pt, sum_band_wd, cnt_band_wd)

    return list_valid_pt, sum_band_wd, cnt_band_wd


# In[7]:


def gauss_distribute(dist_size):
    dist_size = max(dist_size, 1)
    in_dim = int(dist_size / 2)
    in_dim_mul_2_odd = 2 * in_dim + 1
    in_dim_div_2_odd = int(in_dim / 4) * 2 + 1

    kern = np.zeros((dist_size, dist_size), np.uint8)
    cv.circle(kern, (dist_size, dist_size), in_dim, 255, -1, cv.LINE_AA, shift=1)

    gauss_dist = cv.GaussianBlur(
        kern, (in_dim_mul_2_odd, in_dim_mul_2_odd), in_dim_div_2_odd
    )

    return gauss_dist


def get_multi_color_heatmap_and_alpha_img(
    in_list_valid_pt,
    im_ref_ht,
    im_ref_wd,
    sum_band_wd,
    cnt_band_wd,
    color_scheme_available_flag,
    color_scheme,
    color_hex,
    thickness_cntrl,
    print_flag,
):

    base_img = np.zeros((im_ref_ht, im_ref_wd, 3), dtype=np.float32)

    trans_func_list = []
    stretch_control = 10
    for i_val in range(256):
        calc_val = int(
            (1 / (1 + ((stretch_control) ** (1.2 - (i_val / 100))))) * 255 + 0.5
        )
        trans_func_list.append(calc_val)
    trans_func_arr = np.array(trans_func_list)

    big_gauss_ker = gauss_distribute(100)

    for i_cnt in range(len(in_list_valid_pt)):
        r_val = min(int(in_list_valid_pt[i_cnt][0] * im_ref_ht), im_ref_ht - 1)
        r_val = max(0, r_val)
        c_val = min(int(in_list_valid_pt[i_cnt][1] * im_ref_wd), im_ref_wd - 1)
        c_val = max(0, c_val)

        sum_band_wd = max(sum_band_wd, 1)
        cnt_band_wd = max(cnt_band_wd, 1)
        kernal_thik = int((im_ref_wd * sum_band_wd * thickness_cntrl) / cnt_band_wd)

        min_gauss_dist_size = min(
            r_val, c_val, (im_ref_ht - 1 - r_val), (im_ref_wd - 1 - c_val), kernal_thik
        )

        if print_flag:
            print(
                "start drawing for ",
                i_cnt,
                " of ",
                len(in_list_valid_pt),
                " size = ",
                min_gauss_dist_size,
            )

        gauss_ker = cv.resize(
            big_gauss_ker,
            (min_gauss_dist_size, min_gauss_dist_size),
            interpolation=cv.INTER_NEAREST,
        )

        st_r = r_val - int(gauss_ker.shape[0] / 2)
        en_r = st_r + gauss_ker.shape[0]
        st_c = c_val - int(gauss_ker.shape[1] / 2)
        en_c = st_c + gauss_ker.shape[1]

        base_img[st_r:en_r, st_c:en_c, 0] += gauss_ker[:, :]
        base_img[st_r:en_r, st_c:en_c, 1] += gauss_ker[:, :]
        base_img[st_r:en_r, st_c:en_c, 2] += gauss_ker[:, :]

    if print_flag:
        print("np.percentile 100 = ", np.percentile(base_img, 100))
        print("np.percentile 99.999 = ", np.percentile(base_img, 99.999))
        print("np.percentile 99.99 = ", np.percentile(base_img, 99.99))
        print("np.percentile 99.9 = ", np.percentile(base_img, 99.9))
        print("np.percentile 99 = ", np.percentile(base_img, 99))
        print("np.percentile 98 = ", np.percentile(base_img, 98))
        print("max_val = ", np.max(base_img))
        print(np.histogram(base_img, bins=np.arange(0, int(np.max(base_img) + 2)))[0])

    # per_99_99 = np.percentile(base_img, 99.99)
    per_99 = np.percentile(base_img, 99)
    ini_max_val = np.max(base_img)
    ini_max_val = max(ini_max_val, 1)

    if ini_max_val < 5:
        clip_val = ini_max_val
    else:
        per_99 = max(per_99, 1)
        clip_val = per_99

    base_img = np.clip(base_img, 0, clip_val)

    max_val = np.max(base_img)
    max_val = max(max_val, 1)

    if print_flag:
        print("final max = ", max_val)

    base_img *= 255 / max_val
    base_img = base_img.astype(np.uint8)

    # if print_flag:
    #     cv.imshow('nbefore blur', base_img)
    #     cv.waitKey()

    base_img = cv.GaussianBlur(base_img, (31, 31), 21)

    # if print_flag:
    #     print("\nbefore norm")
    #     print(np.histogram(base_img, bins=np.arange(0, int(np.max(base_img) + 2)))[0])

    # if print_flag:
    #     cv.imshow('nbefore norm', base_img)
    #     cv.waitKey()

    d_fact = thickness_cntrl * 2
    sum_band_wd = max(sum_band_wd, 1)
    cnt_band_wd = max(cnt_band_wd, 1)
    d_thik = int((im_ref_wd * sum_band_wd * d_fact) / cnt_band_wd)
    d_thik = int(d_thik / 2) * 2 + 1
    d_thik = max(d_thik, 1)
    d_thik = min(17, d_thik)

    if print_flag:
        print("d_thik = ", d_thik)

    d_std = int(d_thik / 2)
    d_std = int(d_std / 2) * 2 + 1

    blur = cv.GaussianBlur(base_img, (d_thik, d_thik), d_std)

    # if print_flag:
    #     cv.imshow('New blur', blur)
    #     cv.waitKey()

    if color_scheme_available_flag:
        heatmap_img = cv.applyColorMap(blur, color_scheme)
    else:
        heatmap_img = blur
        heatmap_img = heatmap_img.astype(np.float32)

        hex_val = color_hex.lstrip("#")
        rgb_hex_val = list(int(hex_val[i : i + 2], 16) for i in (0, 2, 4))

        heatmap_img[:, :, 0] *= rgb_hex_val[2] / 255
        heatmap_img[:, :, 1] *= rgb_hex_val[1] / 255
        heatmap_img[:, :, 2] *= rgb_hex_val[0] / 255

        heatmap_img = heatmap_img.astype(np.uint8)

    alpha_img = blur

    min_of_255_map0 = min(trans_func_arr[0] + 1, 255)
    alpha_img[alpha_img < min_of_255_map0] = 0
    alpha_img[alpha_img > min_of_255_map0] = 64

    # if print_flag:
    #     cv.imshow('New Image1', heatmap_img)
    #     cv.imshow('New Image2', alpha_img)
    #     cv.waitKey()

    return alpha_img, heatmap_img


# In[9]:


def get_multi_color_heatmap_and_alpha_img_on_trackIDs(
    in_id_list,
    vn_mongo_client,
    in_target_type,
    ms_to_seperate_obj,
    in_timeStamp_min,
    in_timeStamp_max,
    in_siteId,
    in_channelId,
    in_ms_th_dwell_time,
    in_polygon_rc_pt_list,
    poly_ref_ht,
    poly_ref_wd,
    im_ref_ht,
    im_ref_wd,
    in_data_test_flag,
    color_scheme_available_flag,
    color_scheme,
    color_hex,
    thickness_cntrl,
    jpg_alpha_img_path,
    jpg_heatmap_img_path,
    in_print_flag,
):
    logger.info(f"in_id_list: {in_id_list}")
    logger.info(f"vn_mongo_client: {vn_mongo_client}")
    logger.info(f"in_target_type: {in_target_type}")
    logger.info(f"ms_to_seperate_obj: {ms_to_seperate_obj}")
    logger.info(f"in_timeStamp_min: {in_timeStamp_min}")
    logger.info(f"in_timeStamp_max: {in_timeStamp_max}")
    logger.info(f"in_siteId: {in_siteId}")
    logger.info(f"in_channelId: {in_channelId}")
    logger.info(f"in_ms_th_dwell_time: {in_ms_th_dwell_time}")
    logger.info(f"in_polygon_rc_pt_list: {in_polygon_rc_pt_list}")
    logger.info(f"poly_ref_ht: {poly_ref_ht}")
    logger.info(f"poly_ref_wd: {poly_ref_wd}")
    logger.info(f"im_ref_ht: {im_ref_ht}")
    logger.info(f"im_ref_wd: {im_ref_wd}")
    logger.info(f"in_data_test_flag: {in_data_test_flag}")
    logger.info(f"color_scheme_available_flag: {color_scheme_available_flag}")
    logger.info(f"color_scheme: {color_scheme}")
    logger.info(f"color_hex: {color_hex}")
    logger.info(f"thickness_cntrl: {thickness_cntrl}")
    logger.info(f"jpg_alpha_img_path: {jpg_alpha_img_path}")
    logger.info(f"jpg_heatmap_img_path: {jpg_heatmap_img_path}")
    logger.info(f"in_print_flag: {in_print_flag}")
    vn_pva_db = vn_mongo_client.pvaDB
    pva_coll = "pva_" + str(in_siteId)
    in_vn_pva_collec = vn_pva_db[pva_coll]

    list_valid_pt, sum_band_wd, cnt_band_wd = get_heatmap_points(
        in_id_list,
        in_target_type,
        ms_to_seperate_obj,
        in_timeStamp_min,
        in_timeStamp_max,
        in_siteId,
        in_channelId,
        in_vn_pva_collec,
        in_polygon_rc_pt_list,
        in_ms_th_dwell_time,
        poly_ref_ht,
        poly_ref_wd,
        in_print_flag,
        in_data_test_flag,
    )
    alpha_img, heatmap_img = get_multi_color_heatmap_and_alpha_img(
        list_valid_pt,
        im_ref_ht,
        im_ref_wd,
        sum_band_wd,
        cnt_band_wd,
        color_scheme_available_flag,
        color_scheme,
        color_hex,
        thickness_cntrl,
        in_print_flag,
    )
    # cv.imwrite(jpg_alpha_img_path, alpha_img)
    # cv.imwrite(jpg_heatmap_img_path, heatmap_img)
    # Convert alpha_img to bytes
    success_alpha, encoded_alpha_img = cv.imencode(".jpg", alpha_img)
    if success_alpha:
        alpha_img_bytes = encoded_alpha_img.tobytes()
    else:
        raise ValueError("Alpha image encoding failed")

    # Convert heatmap_img to bytes
    success_heatmap, encoded_heatmap_img = cv.imencode(".jpg", heatmap_img)
    if success_heatmap:
        heatmap_img_bytes = encoded_heatmap_img.tobytes()
    else:
        raise ValueError("Heatmap image encoding failed")
    return alpha_img, heatmap_img, alpha_img_bytes, heatmap_img_bytes


# # In[11]:


# #Execute upto this


# # In[13]:


# #Loop test starts


# # In[29]:


# ms_to_seperate_obj = 300000 #fixed

# in_target_type = 1 #come as input
# in_timeStamp_min = 1735709400000 #come as input
# in_timeStamp_max = 1735711200000 #come as input
# in_siteId = 1 #come as input
# in_channelId = 18 #come as input
# in_ms_th_dwell_time = 2 * 1000 #multiply with 1000 to get in ms  and come as input

# in_polygon_rc_pt_list = [[80, 320], [60, 1200], [400, 1700], [700, 1600], [700, 400]]  #come as input

# in_print_flag = False #keep False
# in_data_test_flag = False #keep False

# poly_ref_ht = 1080 #come as input
# poly_ref_wd = 1920 #come as input

# im_ref_ht = int(poly_ref_ht / 2) #provide the height of the image for heatmap come as input
# im_ref_wd = int(poly_ref_wd / 2) #provide the width of the image for heatmap  come as input

# color_scheme_available_flag = True  #come as input
# color_scheme = 9 #this is fixed for cv.COLORMAP_JET
# color_hex = "#00CC00"  #come as input
# thickness_cntrl = 0.1 #this is fixed unless thicker plot is required

# jpg_alpha_img_path = "C:/Users/vadmin/Documents/MyDevelopments/heatmap/images/alpha_img.jpg"
# jpg_heatmap_img_path = "C:/Users/vadmin/Documents/MyDevelopments/heatmap/images/heatmap_img.jpg"


# # In[31]:


# vn_mongo_client = pymongo.MongoClient('172.16.1.237:27017',
#                      username='root',
#                      password='root@central1234',
#                      authSource='admin',
#                      authMechanism='SCRAM-SHA-256')

# # vn_atb_db = vn_mongo_client.v1
# # atb_coll = "attributeEvents_" + str(in_siteId)
# # in_vn_atb_collec = vn_atb_db[atb_coll]
# # attribute_query_str = '{"metaAttributeEvent.eventTime": {"$gte": 1735636200200, "$lte": 1735637400200}, "metaAttributeEvent.objectType":1, "metaAttributeEvent.sex":"male", "metaAttributeEvent.topColor": {"$in":["blue", "white"]}, "metaAttributeEvent.botomColor":"black"}'
# # df_id_all = in_vn_atb_collec.distinct("metaAttributeEvent.trackId", eval(attribute_query_str))
# # in_id_list = list(set(df_id_all))

# in_trackId_list = [39262]
# in_trackId_list = [39937, 39939, 39942, 39948, 39437, 39951, 39954, 39443, 39955, 39445, 39963, 39965, 39968, 9457, 39970, 39469, 39471, 39472, 39473, 39475, \
# 39992, 39994, 39996, 39485, 39998, 39490, 39491, 40008, 39498, 39500, 40012, 39502, 39503, 40017, 39507, 39508, 39511, 39512, 40025, 39518, \
# 40031, 39524, 39525, 40037, 40038, 40040, 39532, 39538, 39539, 40051, 40052, 39547, 40059, 39549, 39551, 39554, 40067, 40068, 40069, 39560, \
# 39563, 40076, 39566, 39567, 39575, 40088, 39577, 40090, 40091, 39580, 39582, 40094, 40098, 40101, 40103, 40104, 40105, 40112, 39927, 39604, \
# 39606, 39608, 39610, 40122, 40128, 40130, 39619, 39620, 40133, 39624, 40138, 39629, 40145, 39637, 40150, 40152, 39649, 39650, 40161, 39652, \
# 40164, 40167, 39663, 39664, 40177, 39671, 40187, 40188, 40189, 40190, 39679, 39680, 39681, 40191, 40197, 40198, 39688, 39700, 40213, 39702, \
# 39703, 39706, 40219, 40221, 39710, 39713, 39715, 39716, 39717, 40233, 39724, 40245, 39734, 40247, 40248, 40249, 40251, 39740, 39742, 39745, \
# 40261, 39750, 40266, 40267, 39757, 39762, 40274, 39764, 40276, 40278, 40279, 40283, 40284, 39261, 39262, 39773, 39264, 39776, 40287, 39779, \
# 40288, 40294, 39275, 39276, 39789, 40300, 40301, 39283, 40308, 39799, 39800, 39802, 39291, 39292, 39293, 39803, 40314, 40315, 39809, 39810, \
# 40323, 39300, 40325, 40327, 40330, 39312, 39825, 39314, 39315, 40336, 40339, 39318, 39831, 40342, 39833, 39322, 40343, 39325, 39327, 39328, \
# 39329, 40351, 40353, 40356, 39845, 40358, 39336, 39857, 39346, 39859, 39860, 39861, 39863, 39352, 39354, 40380, 39357, 40382, 40384, 39873, \
# 39362, 40386, 39878, 39879, 39369, 40395, 40396, 39374, 39886, 39376, 39888, 39890, 39891, 40400, 40405, 39895, 39385, 39899, 39388, 39900, \
# 39391, 39906, 39912, 39401, 39913, 39920, 39411, 39412, 39413, 39414, 39415, 39926, 39421, 39422, 39935]

# in_trackId_list = in_id_list #come as input


# # In[33]:


# alpha_img, heatmap_img = get_multi_color_heatmap_and_alpha_img_on_trackIDs(in_trackId_list, vn_mongo_client,
#                                                                 in_target_type, ms_to_seperate_obj, in_timeStamp_min, in_timeStamp_max,
#                                                                 in_siteId, in_channelId,
#                                                                 in_ms_th_dwell_time, in_polygon_rc_pt_list,
#                                                                 poly_ref_ht, poly_ref_wd, im_ref_ht, im_ref_wd, in_data_test_flag,
#                                                                 color_scheme_available_flag, color_scheme, color_hex, thickness_cntrl,
#                                                                 jpg_alpha_img_path, jpg_heatmap_img_path, in_print_flag)


# # In[ ]:


# cv.imshow('New Image 1', alpha_img)
# cv.imshow('New Image 2', heatmap_img)
# cv.waitKey()


# # In[ ]:


# alpha_img


# # In[ ]:


# alpha_img.shape


# # In[ ]:


# heatmap_img


# # In[ ]:


# heatmap_img.shape


# # # XXX Data test - Do not include in code below --------------->

# # In[19]:


# vn_atb_db = vn_mongo_client.v1
# atb_coll = "attributeEvents_" + str(in_siteId)
# in_vn_atb_collec = vn_atb_db[atb_coll]


# # In[21]:


# attribute_query = {
#                     "metaAttributeEvent.channelId": Int64(18),
#                     "eventDetails.startTimeStamp": {
#                         '$gte': Int64(1735709400000),
#                         '$lte': Int64(1735711200000)
#                     },
#                     "metaAttributeEvent.objectType":Int64(1)
#                   }

# df_id_all = in_vn_atb_collec.distinct("metaAttributeEvent.trackId", attribute_query)
# in_id_list = list(set(df_id_all))


# # In[23]:


# in_id_list


# # In[ ]:


# # In[ ]:


# in_id_list


# # In[ ]:


# vn_mongo_client = pymongo.MongoClient('172.232.96.122:27017',
#                      username='root',
#                      password='root@central1234',
#                      authSource='admin',
#                      authMechanism='SCRAM-SHA-256')

# vn_pva_db = vn_mongo_client.pvaDB
# pva_coll =  "pva_" + str(in_siteId)
# in_vn_pva_collec = vn_pva_db[pva_coll]
# in_vn_pva_collec


# # In[ ]:


# #cond = {'timeStamp': {'$gte': NumberLong('1720788122665'),'$lte': NumberLong(1735899200000)},'siteId': NumberInt(1),'channelId': NumberInt(1),'objectList': {'$elemMatch': {'i': NumberLong(0),'t': NumberInt(1)}}}
# from bson import Int64
# cond = {'timeStamp': {'$gte': 'NumberLong(1720788122665)','$lte': 'NumberLong(1735899200000)'}}
# query = {
#     'timeStamp': {'$gte': Int64(1720788122665), '$lte': Int64(1735899200000)},
#     'siteId': Int64(1),
#     'channelId': Int64(1),
#     'objectList': {'$elemMatch': {'i': Int64(0), 't': Int64(1)}}
# }

# df_data = in_vn_pva_collec.find(query)


# # In[ ]:


# df_data_list = list(df_data)


# # In[ ]:


# len(df_data_list)


# # In[ ]:


# df_data_list


# # In[ ]:
