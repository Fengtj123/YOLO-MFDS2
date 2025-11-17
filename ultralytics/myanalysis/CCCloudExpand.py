#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/11/27 14:08
# @Author  : Fengtj
# @File    : CloudExpand.py  点云扩充√
# @Software: win10 yolov11 cuda11.8 python3.10
#导入库
import open3d as o3d
import numpy as np
import os
import glob
import random


# 定义添加随机噪声和数据抖动的函数
def add_noise_and_jitter(pcd, noise_level=0.01, jitter_level=0.01):
    """
    对点云数据添加随机噪声和数据抖动。

    参数:
    pcd -- 原始点云对象
    noise_level -- 噪声水平
    jitter_level -- 抖动水平

    返回:
    新的点云对象，包含噪声和抖动
    """
    # 获取点云的点
    points = np.asarray(pcd.points)
    # 添加随机噪声
    noisy_points = points + np.random.normal(0, noise_level, points.shape)
    # 添加数据抖动
    jitter_points = noisy_points + np.random.uniform(-jitter_level, jitter_level, noisy_points.shape)
    # 创建新的点云对象
    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(jitter_points)
    return new_pcd


# 定义添加干扰点的函数
def add_interference_points(pcd):
    """
    随机添加干扰点到点云数据。

    参数:
    pcd -- 原始点云对象

    返回:
    新的点云对象，包含干扰点
    """
    points = np.asarray(pcd.points)
    num_points = len(points)

    # 随机选择干扰点类型
    interference_type = random.choice([
        lambda points: points + np.random.normal(0, 0.01, points.shape),  # 高斯噪声
        lambda points: points + np.random.uniform(-0.01, 0.01, points.shape),  # 均匀噪声
        lambda points: np.where(np.random.rand(num_points, 1) < 0.1, np.zeros_like(points), points),  # 椒盐噪声
        lambda points: np.where(np.random.rand(num_points, 1) < 0.1, 2 * points, points),  # 斑点噪声
        lambda points: points + np.random.poisson(0, points.shape),  # 泊松噪声
    ])

    # 应用干扰点
    new_points = interference_type(points)

    # 创建新的点云对象
    new_pcd = o3d.geometry.PointCloud()
    new_pcd.points = o3d.utility.Vector3dVector(new_points)
    return new_pcd


# 定义处理和保存点云文件的函数
def process_and_save_point_clouds(input_folder, output_folder, file_pattern, num_files=1000):
    """
    处理点云文件并保存新的点云文件。

    参数:
    input_folder -- 输入文件夹路径
    output_folder -- 输出文件夹路径
    file_pattern -- 要处理的文件名模式
    num_files -- 总共需要生成的新文件数量
    """
    # 检查输出文件夹是否存在，不存在则创建
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 获取所有匹配的文件名
    file_names = glob.glob(os.path.join(input_folder, file_pattern))

    # 遍历每个文件名
    for file_name in file_names:
        # 读取点云文件
        pcd = o3d.io.read_point_cloud(file_name)

        # 对每个文件生成num_files个新的点云文件
        for i in range(num_files):
            # 添加干扰点
            new_pcd = add_interference_points(pcd)
            # 构造输出文件名
            output_file_name = f"Xiedi_0_{i}.pcd"
            # 构造完整的输出文件路径
            output_file_path = os.path.join(output_folder, output_file_name)
            # 保存新的点云文件
            o3d.io.write_point_cloud(output_file_path, new_pcd, write_ascii=True)
            print(f"处理完成: {output_file_name}")

            # 如果已经保存了1000个文件，停止循环
            if i + 1 >= num_files:
                break


# 指定输入输出文件夹和文件名模式
input_folder = "G:/CloudData/PCloud/CCCloudMS"
output_folder = "G:/CloudData/PCloud/CCCloudMSExpand"
file_pattern = "Xiedi_0*.pcd"

# 执行函数
process_and_save_point_clouds(input_folder, output_folder, file_pattern, 1000)
print("点云扩充完毕Yeah!!!")