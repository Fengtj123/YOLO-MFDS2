#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/2 11:00
# @Author  : Fengtj
# @File    : Cloud3Dto2D.py  3D点云转为2D点云
# @Software: win10 yolov11 cuda11.8 python3.10

import open3d as o3d
import numpy as np
import cv2
import os

# 定义保存图像的目录
save_dir = "G:/CloudData/TestCloud"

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
        u = int((x * intrinsic.intrinsic_matrix[0, 0] / z) + intrinsic.intrinsic_matrix[0, 2])
        v = int((y * intrinsic.intrinsic_matrix[1, 1] / z) + intrinsic.intrinsic_matrix[1, 2])

        # 检查点是否在图像范围内
        if 0 <= u < intrinsic.width and 0 <= v < intrinsic.height:
            depth_image[v, u] = z  # 更新深度图

    # 将深度图归一化到0-255范围，并转换为uint8类型
    depth_image = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # 构建输出图像的文件名
    output_filename = pcd_file.replace('.pcd', '_depth.png')
    output_path = os.path.join(save_dir, output_filename)

    # 保存图像
    cv2.imwrite(output_path, depth_image)

    print(f"Saved depth image to {output_path}")


'''
定义相机参数，特别是在计算机视觉和3D数据处理（如点云转换为图像）的上下文中，具有重要意义。相机参数通常包括内参（Intrinsic parameters）和外参（Extrinsic parameters）。以下是定义这些参数的一些关键原因：

几何校正：相机内参描述了相机镜头的几何特性，包括焦距（fx, fy）、主点（cx, cy）等。这些参数用于将3D世界坐标转换为2D图像坐标，或者反过来，这对于图像校正和几何变换至关重要。

深度感知：在3D重建和点云处理中，了解相机的深度感知能力（即其z轴的尺度）是必要的。这通常涉及到焦距和传感器尺寸，它们决定了相机感知深度的能力。

图像矫正：相机内参可以用来矫正镜头畸变，如桶形畸变或枕形畸变。这对于获取高质量的图像和准确的3D测量至关重要。

图像配准：在多视图几何中，相机参数用于图像配准，即将多个相机捕获的图像对齐到一个共同的参考框架中。这对于立体视觉和全景图像拼接等应用至关重要。

3D到2D的投影：在将3D点云或模型投影到2D图像时，相机内参提供了必要的映射信息，确保点云中的点能够正确地显示在图像上。

增强现实（AR）和虚拟现实（VR）：在AR和VR应用中，相机参数用于正确地渲染虚拟对象，使其与现实世界中的物体和场景相匹配。

机器学习和计算机视觉算法：在训练机器学习模型进行对象检测、跟踪或分类时，准确的相机参数可以提高模型的性能和准确性。

传感器融合：在自动驾驶和其他需要传感器融合的应用中，相机参数用于整合来自不同传感器（如雷达、激光雷达、IMU）的数据，以获得更全面的环境理解。
'''