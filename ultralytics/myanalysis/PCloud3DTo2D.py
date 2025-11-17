#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/21 8:38
# @Author  : Fengtj
# @File    : PCloud3DTo2D.py
# @Software: win10 yolov11 cuda11.8 python3.10
import open3d as o3d
import numpy as np
import os
import matplotlib.pyplot as plt  # 可选，用于显示图像

# 读取PCD文件
pcd_file_path = 'G:\CloudData\PCloud\CCCloudMSExpand\Xiedi_0_0.pcd'  # 替换为您的PCD文件路径
pcd = o3d.io.read_point_cloud(pcd_file_path)

# 获取点云数据
points = np.asarray(pcd.points)

# 获取点云的最小和最大边界（用于后续计算像素位置）
min_bound = np.min(points, axis=0)
max_bound = np.max(points, axis=0)

# 定义图像的尺寸
image_width = 512
image_height = 512

# 初始化深度图像（使用最大可能的深度值填充）
depth_image = np.full((image_height, image_width), float('inf'))

# 将点云投影到图像平面上，并计算深度值
for point in points:
    # 计算x和z像素位置
    x = int((point[0] - min_bound[0]) / (max_bound[0] - min_bound[0]) * (image_width - 1))  # x轴对应水平面
    z = int((1 - (point[2] - min_bound[2]) / (max_bound[2] - min_bound[2])) * (image_height - 1))  # z轴对应垂直面，反转y轴

    # 检查像素位置是否在图像范围内
    if 0 <= x < image_width and 0 <= z < image_height:
        # 更新深度值（取较小的值，因为更小的y值表示更深的点）
        depth_image[z, x] = min(depth_image[z, x], point[1])

# 检查深度图像中是否所有值都是inf（即没有有效的深度值）
if np.all(depth_image == float('inf')):
    raise ValueError("No valid depth values found in the point cloud.")

# 归一化深度图像到0-255范围
min_depth = np.min(depth_image[depth_image != float('inf')])  # 忽略仍然是inf的无效值
max_depth = np.max(depth_image)
depth_image_valid = depth_image[depth_image != float('inf')]  # 提取有效值进行归一化
depth_image_normalized = ((depth_image_valid - min_depth) / (max_depth - min_depth)) * 255
depth_image_normalized = depth_image_normalized.astype(np.uint8)

# 由于我们之前去除了inf值，现在需要将它们放回原位置，但用0或其他值替换
depth_image_filled = np.zeros_like(depth_image, dtype=np.uint8)
depth_image_filled[depth_image != float('inf')] = depth_image_normalized

# 指定保存图像的文件夹
output_dir = r'G:\ultralytics_Transformer_YoloV110\ultralytics-rub\ultralytics\myanalysis\PCloudOutput'  # 替换为您想要保存图像的文件夹路径
os.makedirs(output_dir, exist_ok=True)  # 确保文件夹存在

# 生成完整的文件路径并保存图像
output_file = os.path.join(output_dir, 'depth_image.png')
plt.imshow(depth_image_filled, cmap='gray')  # 使用matplotlib显示（可选）
plt.title('Depth Image from PCD')
plt.axis('off')  # 隐藏坐标轴
plt.savefig(output_file)  # 保存图像
# 如果不需要显示图像，可以注释掉或删除下一行
# plt.show()