#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/16 9:41
# @Author  : Fengtj
# @File    : PCloudCompare.py
# @Software: win10 yolov11 cuda11.8 python3.10


import numpy as np
import open3d as o3d


# 读取点云文件
def read_point_cloud(file_path):
    return o3d.io.read_point_cloud(file_path)


# 合并点云数据（如果需要）
'''def merge_point_clouds(pcd1, pcd2):
    return pcd1 + pcd2'''


# 下采样点云数据（可选）
def downsample_point_cloud(pcd, voxel_size=0.005):
    return pcd.voxel_down_sample(voxel_size)


# 估计法线（可选）
def estimate_normals(pcd, search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)):
    pcd.estimate_normals(search_param)
    return pcd


# 创建3D模型（使用泊松重建）
def create_mesh(pcd, depth=8):
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth)
    return mesh


# 可视化结果
def visualize_geometry(geometry_list):
    o3d.visualization.draw_geometries(geometry_list)


def main():
    # 读取点云文件
    pcd_without_shoe = read_point_cloud("G:\CloudData\PCloud\CDenoiseCloud\YouXiedi_0.pcd")
    pcd_with_shoe = read_point_cloud("G:\CloudData\PCloud\CDenoiseCloud\WuXiedi_0.pcd")

    # 合并点云（根据需求决定是否合并，如果是对比有无鞋底的情况，可能不需要合并）
    # merged_pcd = merge_point_clouds(pcd_without_shoe, pcd_with_shoe)

    # 分别对有无鞋底的点云进行下采样（可根据实际情况调整voxel_size参数）
    downsampled_without_shoe = downsample_point_cloud(pcd_without_shoe)
    downsampled_with_shoe = downsample_point_cloud(pcd_with_shoe)

    # 估计法线（可根据实际情况调整相关搜索参数）
    pcd_with_normals_without_shoe = estimate_normals(downsampled_without_shoe)
    pcd_with_normals_with_shoe = estimate_normals(downsampled_with_shoe)

    # 创建3D模型（可根据实际效果调整泊松重建的depth参数）
    mesh_without_shoe = create_mesh(pcd_with_normals_without_shoe)
    mesh_with_shoe = create_mesh(pcd_with_normals_with_shoe)

    # 可视化结果，这里可以同时可视化有无鞋底的模型对比，也可以分开可视化
    visualize_geometry([mesh_without_shoe, mesh_with_shoe])


if __name__ == "__main__":
    main()