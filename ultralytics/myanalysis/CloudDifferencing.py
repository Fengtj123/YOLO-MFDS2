#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/11/29 15:46
# @Author  : Fengtj
# @File    : CloudDifferencing.py 将融合的点云进行差分操作:通过去噪之后的点云文件进行操作
# @Software: win10 yolov11 cuda11.8 python3.10
# 注：运行不到，计划使用其他方法

import os
import open3d as o3d
import numpy as np
import random

# 设置文件夹路径
source_folder = "G:\\CloudData\\DenoiseCloud"
differencing_folder = "G:/CloudData/DifferencingCloud"

# 确保差分文件夹存在
if not os.path.exists(differencing_folder):
    os.makedirs(differencing_folder)

# 上采样函数，使用随机扰动进行上采样
def upsample_point_cloud(pcd, num_points):
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals) if pcd.has_normals() else np.zeros(points.shape)
    new_points = []
    for point, normal in zip(points, normals):
        # 在法线方向上添加随机扰动
        perturbation = np.random.normal(0, 0.01, 3) * normal  # scale_factor设置为0.01
        new_points.append(point + perturbation)
    new_points = np.array(new_points)
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(new_points))  # 正确使用构造函数

# 进行对齐和差分操作
for i in range(3):  # 假设我们处理前三个文件
    youxiedi_filename = f"YouXiedi_{i}.pcd"
    wuxiedi_filename = f"WuXiedi_{i}.pcd"

    # 构建完整的文件路径
    youxiedi_path = os.path.join(source_folder, youxiedi_filename)
    wuxiedi_path = os.path.join(source_folder, wuxiedi_filename)

    # 检查文件是否存在
    if not (os.path.exists(youxiedi_path) and os.path.exists(wuxiedi_path)):
        print(f"File {youxiedi_filename} or {wuxiedi_filename} does not exist. Skipping.")
        continue

    # 读取PCD文件
    youxiedi_cloud = o3d.io.read_point_cloud(youxiedi_path)
    wuxiedi_cloud = o3d.io.read_point_cloud(wuxiedi_path)

    # 上采样点云
    youxiedi_cloud_upsampled = upsample_point_cloud(youxiedi_cloud, len(youxiedi_cloud.points) * 2)  # 增加到原来的2倍点数
    wuxiedi_cloud_upsampled = upsample_point_cloud(wuxiedi_cloud, len(wuxiedi_cloud.points) * 2)

    # 对齐点云：使用ICP算法
    reg_p2p = o3d.pipelines.registration.registration_icp(
        youxiedi_cloud_upsampled, wuxiedi_cloud_upsampled, 0.05, np.identity(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )

    # 提取变换矩阵
    transformation = reg_p2p.transformation

    # 应用变换
    youxiedi_cloud.transform(transformation)

    # 计算差分
    diff_points = np.asarray(youxiedi_cloud.points) - np.asarray(wuxiedi_cloud.points)
    #形状不太对
    print("计算差分")
    differencing_cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(diff_points))  # 正确使用构造函数

    # 保存差分后的PCD文件
    differencing_filename = f"YouXiedi_{i}_WuXiedi_{i}.pcd"
    differencing_path = os.path.join(differencing_folder, differencing_filename)
    o3d.io.write_point_cloud(differencing_path, differencing_cloud, write_ascii=True)
    print("保存处理的pcd文件"+differencing_filename)

    # 计算对齐的准确率
    distance = np.linalg.norm(reg_p2p.transformation[:3, 3])
    print(f"Alignment accuracy for file {i}: {distance:.4f}")

    # 随机选择一个文件显示对比图
    if i == random.randint(0, 2):
        print("Displaying a random comparison:")
        # 显示对比图
        o3d.visualization.draw_geometries([youxiedi_cloud, wuxiedi_cloud], window_name=f"YouXiedi_{i} vs WuXiedi_{i}")

# 打印处理完成的消息
print("All files have been processed.")