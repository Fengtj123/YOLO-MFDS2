#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/13 10:58
# @Author  : Fengtj
# @File    : PCloudKuoChong.py  点云扩充√
# @Software: win10 yolov11 cuda11.8 python3.10

# 导入库
import open3d as o3d
import numpy as np
import os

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

# 定义处理和保存点云文件的函数
def process_and_save_point_clouds(input_folder, output_folder_wu, output_folder_you, file_names, num_files=5):
    """
    处理点云文件并保存新的点云文件。

    参数:
    input_folder -- 输入文件夹路径
    output_folder_wu -- 输出文件夹路径（Wu_XiangJi）
    output_folder_you -- 输出文件夹路径（You_XiangJi）
    file_names -- 要处理的文件名列表
    num_files -- 每个原始文件生成的新文件数量
    """
    # 检查输出文件夹是否存在，不存在则创建
    os.makedirs(output_folder_wu, exist_ok=True)
    os.makedirs(output_folder_you, exist_ok=True)

    # 遍历每个文件名
    for file_name in file_names:
        # 构造完整的文件路径
        file_path = os.path.join(input_folder, file_name)
        # 读取点云文件
        pcd = o3d.io.read_point_cloud(file_path)

        # 对每个文件生成num_files个新的点云文件
        for i in range(num_files):
            # 添加噪声和抖动
            new_pcd = add_noise_and_jitter(pcd)
            # 构造输出文件名
            output_file_name = f"{os.path.splitext(file_name)[0]}_{i}.pcd"
            # 根据文件名决定输出路径
            if file_name.startswith("Wu_XiangJi"):
                output_file_path = os.path.join(output_folder_wu, output_file_name)
            else:
                output_file_path = os.path.join(output_folder_you, output_file_name)
            # 保存新的点云文件
            o3d.io.write_point_cloud(output_file_path, new_pcd, write_ascii=True)
            print(f"处理完成: {output_file_name}")

# 指定输入输出文件夹和文件名
input_folder = r"G:\CloudData\Cloud"
output_folder_wu = r"G:\CloudData\PCloud\KuoChongWu"
output_folder_you = r"G:\CloudData\PCloud\KuoChongYou"
file_names = [f"Wu_XiangJi{i}.pcd" for i in range(1, 5)] + [f"You_XiangJi{i}.pcd" for i in range(1, 5)]

# 执行函数
process_and_save_point_clouds(input_folder, output_folder_wu, output_folder_you, file_names)
print("点云扩充完毕Yeah!!!")