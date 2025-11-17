#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/11 14:05
# @Author  : Fengtj
# @File    : ChaJiCloud.py
# @Software: win10 yolov11 cuda11.8 python3.10

import open3d as o3d
import numpy as np

# 读取两个PCD文件
pcd1 = o3d.io.read_point_cloud("G:\CloudData\TestCloud\YouXiedi_01.pcd")
pcd2 = o3d.io.read_point_cloud("G:\CloudData\TestCloud\WuXiedi_01.pcd")

# 将点云转换为numpy数组
points1 = np.asarray(pcd1.points)
points2 = np.asarray(pcd2.points)

# 计算差集，找出存在于points1中但不在points2中的点
# 这里使用广播机制来比较两个数组中的点
dist_matrix = np.linalg.norm(points1[:, None] - points2[None, :], axis=2)
is_diff = np.all(dist_matrix > 1e-6, axis=1)  # 假设两个点之间的距离大于1e-6则认为不同

# 创建一个新的点云对象来存储差集结果
diff_pcd = o3d.geometry.PointCloud()
diff_pcd.points = o3d.utility.Vector3dVector(points1[is_diff])

# 保存差集结果为PCD文件
o3d.io.write_point_cloud("G:\CloudData\TestCloud\YouXiedi_01_WuXiedi_01_diff.pcd", diff_pcd)

# 可视化差集结果
o3d.visualization.draw_geometries([diff_pcd])