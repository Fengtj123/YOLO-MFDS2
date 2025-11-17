#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/13 11:06
# @Author  : Fengtj
# @File    : PCloudMerge.py 点云融合
# @Software: win10 yolov11 cuda11.8 python3.10

import open3d as o3d
import numpy as np
import os
import random
from datetime import datetime

# 定义文件夹路径
input_folderWu = "G:/CloudData/PCloud/KuoChongWu"
input_folderYou = "G:/CloudData/PCloud/KuoChongYou"
registration_folder = "G:/CloudData/PCloud/CRegistrationCloud"
merge_folder = "G:/CloudData/PCloud/CMergeCloud"

# 确保输出文件夹存在
if not os.path.exists(registration_folder):
    os.makedirs(registration_folder)
if not os.path.exists(merge_folder):
    os.makedirs(merge_folder)


# 读取PCD文件
def read_pcd(file_path):
    return o3d.io.read_point_cloud(file_path)


# 应用变换矩阵到点云
def apply_transformation(pcd, transformation_matrix):
    points = np.asarray(pcd.points)
    transformed_points = points @ transformation_matrix[:3, :3].T + transformation_matrix[:3, 3]
    transformed_pcd = o3d.geometry.PointCloud()
    transformed_pcd.points = o3d.utility.Vector3dVector(transformed_points)
    return transformed_pcd


# 保存PCD文件
def save_pcd(pcd, file_path):
    o3d.io.write_point_cloud(file_path, pcd, write_ascii=True)


# 定义偏移矩阵
transformation_matrices = {
    "You_XiangJi2": np.array([
        [-0.999133, 0.0219413, 0.0353688, 53.0476],
        [0.028626, 0.979121, 0.201251, -138.853],
        [-0.0302146, 0.202089, -0.978901, 1020.93],
        [0, 0, 0, 1]
    ]),
    "You_XiangJi3": np.array([
        [0.591246, 0.144699, -0.793404, 439.534],
        [-0.149266, 0.98641, 0.068666, -33.4643],
        [0.792558, 0.0778294, 0.60481, 248.62],
        [0, 0, 0, 1]
    ]),
    "You_XiangJi4": np.array([
        [-0.553767, -0.0931491, 0.827445, -397.738],
        [0.121594, 0.974025, 0.191027, -95.8189],
        [-0.823746, 0.206396, -0.528056, 795.991],
        [0, 0, 0, 1]
    ]),
    "Wu_XiangJi2": np.array([
        [-0.999133, 0.0219413, 0.0353688, 53.0476],
        [0.028626, 0.979121, 0.201251, -138.853],
        [-0.0302146, 0.202089, -0.978901, 1020.93],
        [0, 0, 0, 1]
    ]),
    "Wu_XiangJi3": np.array([
        [0.591246, 0.144699, -0.793404, 439.534],
        [-0.149266, 0.98641, 0.068666, -33.4643],
        [0.792558, 0.0778294, 0.60481, 248.62],
        [0, 0, 0, 1]
    ]),
    "Wu_XiangJi4": np.array([
        [-0.553767, -0.0931491, 0.827445, -397.738],
        [0.121594, 0.974025, 0.191027, -95.8189],
        [-0.823746, 0.206396, -0.528056, 795.991],
        [0, 0, 0, 1]
    ])
}

# 读取并配准点云
total_files = 5  # 总文件数
for i in range(total_files):
    print(f"Processing file: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {i}")

    # 配准You_XiangJi点云
    you_reference_pcd = read_pcd(os.path.join(input_folderYou, f"You_XiangJi1_{i}.pcd"))
    you_registered_pcds = []
    for camera_id in [2, 3, 4]:
        prefix = f"You_XiangJi{camera_id}"
        file_name = f"{prefix}_{i}.pcd"
        file_path = os.path.join(input_folderYou, file_name)
        if os.path.exists(file_path):
            pcd = read_pcd(file_path)
            transformation_matrix = transformation_matrices.get(prefix)
            aligned_pcd = apply_transformation(pcd, transformation_matrix)
            you_registered_pcds.append(aligned_pcd)
            save_pcd(aligned_pcd, os.path.join(registration_folder, file_name))  # 保存配准后的文件
        else:
            print(f"文件不存在，跳过: {file_name}")

    # 融合You_XiangJi点云
    if you_registered_pcds:
        merged_pcd = you_registered_pcds[0]
        for pcd in you_registered_pcds[1:]:
            merged_pcd += pcd
        output_name = f"YouXiedi_{i}.pcd"
        output_path = os.path.join(merge_folder, output_name)
        save_pcd(merged_pcd, output_path)
        print(f"融合并保存: {output_name}")

    # 配准Wu_XiangJi点云
    wu_reference_pcd = read_pcd(os.path.join(input_folderWu, f"Wu_XiangJi1_{i}.pcd"))
    wu_registered_pcds = []
    for camera_id in [2, 3, 4]:
        prefix = f"Wu_XiangJi{camera_id}"
        file_name = f"{prefix}_{i}.pcd"
        file_path = os.path.join(input_folderWu, file_name)
        if os.path.exists(file_path):
            pcd = read_pcd(file_path)
            transformation_matrix = transformation_matrices.get(prefix)
            aligned_pcd = apply_transformation(pcd, transformation_matrix)
            wu_registered_pcds.append(aligned_pcd)
            save_pcd(aligned_pcd, os.path.join(registration_folder, file_name))  # 保存配准后的文件
        else:
            print(f"文件不存在，跳过: {file_name}")

    # 融合Wu_XiangJi点云
    if wu_registered_pcds:
        merged_pcd = wu_registered_pcds[0]
        for pcd in wu_registered_pcds[1:]:
            merged_pcd += pcd
        output_name = f"WuXiedi_{i}.pcd"
        output_path = os.path.join(merge_folder, output_name)
        save_pcd(merged_pcd, output_path)
        print(f"融合并保存: {output_name}")

# 随机选择一个融合后的PCD文件进行可视化对比
selected_index = random.randint(0, total_files - 1)
selected_file_name_you = f"YouXiedi_{selected_index}.pcd"
selected_file_name_wu = f"WuXiedi_{selected_index}.pcd"
selected_file_path_you = os.path.join(merge_folder, selected_file_name_you)
selected_file_path_wu = os.path.join(merge_folder, selected_file_name_wu)

if os.path.exists(selected_file_path_you) and os.path.exists(selected_file_path_wu):
    selected_pcd_you = read_pcd(selected_file_path_you)
    selected_pcd_wu = read_pcd(selected_file_path_wu)
    original_pcd_you = read_pcd(os.path.join(input_folderYou, f"You_XiangJi1_{selected_index}.pcd"))
    original_pcd_wu = read_pcd(os.path.join(input_folderWu, f"Wu_XiangJi1_{selected_index}.pcd"))

    original_pcd_you.paint_uniform_color([1, 0.706, 0])  # 黄色
    selected_pcd_you.paint_uniform_color([0, 0.651, 0.929])  # 青色
    original_pcd_wu.paint_uniform_color([1, 0.706, 0])  # 黄色
    selected_pcd_wu.paint_uniform_color([0, 0.651, 0.929])  # 青色

    o3d.visualization.draw_geometries([original_pcd_you, selected_pcd_you],
                                      window_name="Before and After Registration - YouXiangJi", width=800, height=600,
                                      left=200, top=200)
    o3d.visualization.draw_geometries([original_pcd_wu, selected_pcd_wu],
                                      window_name="Before and After Registration - WuXiangJi", width=800, height=600,
                                      left=200, top=200 + 600)

    print(f"显示配准对比图: {selected_file_name_you} 和 {selected_file_name_wu}")
else:
    print(f"融合文件 {selected_file_name_you} 或 {selected_file_name_wu} 不存在，无法显示对比图。")

print("所有配准和融合操作完成，结果已保存到G:\\CloudData\\PCloud\\RegistrationCloud和G:\\CloudData\\PCloud\\MergeCloud")