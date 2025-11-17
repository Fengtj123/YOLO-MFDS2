#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/21 19:55
# @Author  : Fengtj
# @File    : PCloud3DTO2DXZ.py
# @Software: win10 yolov11 cuda11.8 python3.10
import open3d as o3d
import numpy as np
import cv2
import os

# 定义保存图像的目录
save_dir = "G:\\CloudData\\PCloud\\CCCloudMSExpand"
output_dir = "G:\\CloudData\\PCloud\\PClouddepthXZ"  # 新的保存目录

# 确保输出目录存在
os.makedirs(output_dir, exist_ok=True)

# 获取目录下所有.pcd文件
pcd_files = [f for f in os.listdir(save_dir) if f.endswith('.pcd')]

# 定义相机内参
intrinsic = o3d.camera.PinholeCameraIntrinsic()
intrinsic.set_intrinsics(width=640, height=480, fx=525.0, fy=525.0, cx=319.5, cy=239.5)

# 遍历所有点云文件
for pcd_file in pcd_files:
    # 读取点云文件
    pcd = o3d.io.read_point_cloud(os.path.join(save_dir, pcd_file))

    # 初始化深度图
    depth_image = np.zeros((intrinsic.height, intrinsic.width), dtype=np.float32)

    # 遍历每个点，计算其在图像上的投影
    for point in np.asarray(pcd.points):
        x, y, z = point
        # 检查z值是否有效
        if z != 0:
            u = int((x * intrinsic.intrinsic_matrix[0, 0] / z) + intrinsic.intrinsic_matrix[0, 2])
            v = int((y * intrinsic.intrinsic_matrix[1, 1] / z) + intrinsic.intrinsic_matrix[1, 2])

            # 检查点是否在图像范围内
            if 0 <= u < intrinsic.width and 0 <= v < intrinsic.height:
                depth_image[v, u] = z  # 更新深度图

    # 将深度图归一化到0-255范围，并转换为uint8类型
    depth_image = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # 构建输出图像的文件名
    output_filename = pcd_file.replace('.pcd', '_depthxz.png')
    output_path = os.path.join(output_dir, output_filename)  # 使用新的输出目录

    # 保存图像
    cv2.imwrite(output_path, depth_image)

    print(f"Saved depth image to {output_path}")