#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/13 11:25
# @Author  : Fengtj
# @File    : PCloudDenoise.py
# @Software: win10 yolov11 cuda11.8 python3.10

import open3d as o3d
import os
import numpy as np
import random


def connected_components_analysis(input_folder, output_folder):
    # 获取输入文件夹下的所有文件路径列表
    file_list = []
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            file_path = os.path.join(root, file)
            file_list.append(file_path)

    # 对文件列表按照文件名进行排序（这里假设文件名符合一定的顺序规则，比如数字编号顺序等）
    file_list.sort()

    # 按照排序后的文件列表依次处理文件
    for file_path in file_list:
        file_name = os.path.basename(file_path)
        print(f"正在处理文件: {file_name}")
        # 读取点云文件
        pcd = o3d.io.read_point_cloud(file_path)
        points = np.asarray(pcd.points)

        # 构建KD树用于搜索近邻点
        pcd_tree = o3d.geometry.KDTreeFlann(pcd)

        # 标记数组，初始化为 -1 表示未分类
        labels = np.full(len(points), -1, dtype=int)
        label_count = 0

        # 遍历每个点进行连通域标记
        for i in range(len(points)):
            if labels[i]!= -1:
                continue
            label_count += 1
            labels[i] = label_count
            queue = [i]
            while queue:
                current_index = queue.pop(0)
                [_, idx, _] = pcd_tree.search_radius_vector_3d(pcd.points[current_index], 0.5)
                for j in idx:
                    if labels[j] == -1:
                        labels[j] = label_count
                        queue.append(j)

        # 统计每个连通域包含的点数
        unique_labels, counts = np.unique(labels, return_counts=True)
        label_counts_dict = dict(zip(unique_labels, counts))

        # 找到点数最多的连通域标签（排除背景标签 0，如果有）
        max_label = max((label for label in unique_labels if label!= 0), key=lambda x: label_counts_dict[x],
                        default=None)

        if max_label is not None:
            # 提取点数最多的连通域的点云
            max_label_mask = (labels == max_label)
            max_label_points = points[max_label_mask]
            max_label_pcd = o3d.geometry.PointCloud()
            max_label_pcd.points = o3d.utility.Vector3dVector(max_label_points)

            # 保存处理后的点云文件到输出文件夹
            output_file_path = os.path.join(output_folder, file_name)
            o3d.io.write_point_cloud(output_file_path, max_label_pcd, format='pcd', write_ascii=True)

    # 随机选择一个已处理的文件进行可视化对比（确保已经处理过文件，即列表非空）
    if file_list:
        random_file_path = random.choice(file_list)
        random_file_name = os.path.basename(random_file_path)
        # 读取原始点云
        original_pcd = o3d.io.read_point_cloud(random_file_path)
        # 读取处理后的点云
        processed_pcd_path = os.path.join(output_folder, random_file_name)
        processed_pcd = o3d.io.read_point_cloud(processed_pcd_path)

        # 获取去除掉的点云（原始点云减去处理后点云）
        removed_points = np.asarray(original_pcd.points)
        processed_points = np.asarray(processed_pcd.points)
        removed_mask = np.array([point not in processed_points for point in removed_points], dtype=bool)
        removed_pcd = o3d.geometry.PointCloud()
        removed_pcd.points = o3d.utility.Vector3dVector(removed_points[removed_mask])
        removed_pcd.paint_uniform_color([1, 0, 1])  # 将去除的点云设置为粉色

        processed_pcd.paint_uniform_color([0, 0, 1])  # 将处理后的点云设置为蓝色

        # 可视化对比
        o3d.visualization.draw_geometries([original_pcd, removed_pcd, processed_pcd])


if __name__ == "__main__":
    input_folder = r"G:\\CloudData\\PCloud\\CMergeCloud"
    output_folder = r"G:\\CloudData\\PCloud\\CDenoiseCloud"
    connected_components_analysis(input_folder, output_folder)