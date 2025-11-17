#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/16 9:00
# @Author  : Fengtj
# @File    : PCloudSegment.py
# @Software: win10 yolov11 cuda11.8 python3.10

import numpy as np
import open3d as o3d


# 读取点云文件
def read_point_cloud(file_path):
    return o3d.io.read_point_cloud(file_path)


# 下采样点云数据（可选，可根据实际数据量情况决定是否使用及调整参数）
def downsample_point_cloud(pcd, voxel_size=0.005):
    return pcd.voxel_down_sample(voxel_size)


# 基于平面模型进行点云分割，尝试分割出鞋底所在平面（这里假设鞋底相对接近平面，可能需根据实际调整参数）
def segment_plane(pcd, distance_threshold=0.01, ransac_n=3, num_iterations=1000):
    plane_model, inliers = pcd.segment_plane(distance_threshold, ransac_n, num_iterations)
    inlier_cloud = pcd.select_by_index(inliers)
    outlier_cloud = pcd.select_by_index(inliers, invert=True)
    return inlier_cloud, outlier_cloud


# 提取鞋底部分（假设分割出的平面部分就是鞋底，可能需要更多判断和调整来更精准提取）
def extract_shoe_sole(pcd):
    # 先下采样减少计算量（可调整参数）
    downsampled_pcd = downsample_point_cloud(pcd)
    # 分割平面获取可能的鞋底部分（调整参数来适配实际数据）
    sole_cloud, _ = segment_plane(downsampled_pcd)
    return sole_cloud


# 估计法线（可选，为后续处理如泊松重建等提供更好的效果，可调整参数）
def estimate_normals(pcd, search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)):
    pcd.estimate_normals(search_param)
    return pcd


# 创建3D模型（使用泊松重建，可根据实际情况调整depth参数）
def create_mesh(pcd, depth=8):
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth)
    return mesh


# 可视化结果
def visualize_geometry(geometry_list):
    o3d.visualization.draw_geometries(geometry_list)


def main():
    # 读取有鞋底的点云文件
    pcd_with_shoe = read_point_cloud("G:\CloudData\PCloud\CDenoiseCloud\WuXiedi_0.pcd")
    # 读取无鞋底的点云文件
    pcd_without_shoe = read_point_cloud("G:\CloudData\PCloud\CDenoiseCloud\YouXiedi_0.pcd")

    # 提取有鞋底点云文件中的鞋底部分
    sole_pcd = extract_shoe_sole(pcd_with_shoe)

    # 对提取的鞋底部分点云估计法线（可调整参数）
    sole_pcd_with_normals = estimate_normals(sole_pcd)

    # 创建鞋底的3D模型（可调整参数）
    sole_mesh = create_mesh(sole_pcd_with_normals)

    # 可视化鞋底的3D模型
    visualize_geometry([sole_mesh])

    # 以下是简单尝试获取鞋底胶线位置（这里只是简单示例，实际可能需更复杂算法，比如基于边缘检测等）
    # 可以先将点云转换为numpy数组方便处理
    points = np.asarray(sole_pcd.points)
    # 假设胶线位置可能处于鞋底点云的边缘部分，可以简单通过寻找边界点来初步判断（很粗糙的方式）
    # 这里简单示例，比如找x坐标最大最小值对应的点作为边缘点示例（实际远远不够准确）
    x_min_index = np.argmin(points[:, 0])
    x_max_index = np.argmax(points[:, 0])
    edge_points = points[[x_min_index, x_max_index], :]
    edge_pcd = o3d.geometry.PointCloud()
    edge_pcd.points = o3d.utility.Vector3dVector(edge_points)
    visualize_geometry([sole_pcd, edge_pcd])  # 同时可视化鞋底点云和初步判断的边缘点（胶线位置示意）


if __name__ == "__main__":
    main()