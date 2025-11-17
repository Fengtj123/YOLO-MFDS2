#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/23 14:40
# @Author  : Fengtj
# @File    : HouShiTuXuanRanJPG.py
# @Software: win10 yolov11 cuda11.8 python3.10

import open3d as o3d
import numpy as np
from PIL import Image
import os
import random
import psutil
from memory_profiler import profile

# 定义源文件夹和目标文件夹路径
source_folder = r"G:\CloudData\PCloud\CCCloudMSExpand"
target_folder = r"G:\CloudData\PCloud\HouShiTuXuanRanJPG"

# 确保目标文件夹存在
if not os.path.exists(target_folder):
    os.makedirs(target_folder)

# 获取源文件夹内所有PCD文件
pcd_files = [f for f in os.listdir(source_folder) if f.endswith('.pcd')]


@profile
def process_pcd_files():
    for i, pcd_file in enumerate(pcd_files):
        print(f"正在处理文件: {pcd_file} ({i + 1}/{len(pcd_files)})")  # 显示当前处理的文件

        # 检查当前Python进程的资源使用情况（初始状态）
        process = psutil.Process()
        print(f"内存使用（处理前）: {process.memory_info().rss / (1024 ** 3):.2f} MB")
        print(f"CPU时间（处理前）: {process.cpu_times().user} 秒")

        # 读取PCD文件
        pcd_file_path = os.path.join(source_folder, pcd_file)
        pcd = o3d.io.read_point_cloud(pcd_file_path)
        # 检查读取点云后内存使用情况
        process = psutil.Process()
        print(f"内存使用（读取点云后）: {process.memory_info().rss / (1024 ** 3):.2f} MB")

        # 检查点云是否为空
        if pcd.is_empty():
            print(f"警告：{pcd_file} 是空的点云，跳过此文件。")
            continue

        # 创建新的可视化窗口
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False)  # 创建不可见的窗口

        # 添加点云到可视化窗口
        vis.add_geometry(pcd)
        # 检查添加点云到窗口后内存使用情况
        process = psutil.Process()
        print(f"内存使用（添加点云到窗口后）: {process.memory_info().rss / (1024 ** 3):.2f} MB")

        # 获取视图控制对象
        view_control = vis.get_view_control()

        # 设置后视图的相机参数
        view_control.set_front([0, 1, 0])  # 设置视图方向为后视图
        view_control.set_lookat([0, 0, 0])  # 设置视点位置
        view_control.set_up([0, 0, 1])  # 设置上方向
        view_control.set_zoom(0.8)  # 设置缩放比例

        # 设置点的大小
        point_size = 0.1  # 可以根据需要调整点的大小
        render_option = vis.get_render_option()
        render_option.point_size = point_size

        # 渲染并保存图像
        vis.update_geometry(pcd)
        vis.poll_events()
        vis.update_renderer()
        image = vis.capture_screen_float_buffer()
        # 检查渲染后内存使用情况
        process = psutil.Process()
        print(f"内存使用（渲染后）: {process.memory_info().rss / (1024 ** 3):.2f} MB")

        # 检查图像是否为空
        if np.all(image == np.array([1, 1, 1])):
            print(f"警告：{pcd_file} 渲染结果为空，可能点云不可见。")
            continue

        # 将图像转换为PIL图像并保存为JPG文件
        image = (255 * np.asarray(image)).astype(np.uint8)
        img = Image.fromarray(image, "RGB")
        save_path = os.path.join(target_folder, pcd_file.replace('.pcd', '.jpg'))
        img.save(save_path)  # 保存为JPG文件

        # 关闭并销毁可视化窗口，同时释放相关资源
        vis.clear_geometries()
        vis.remove_geometry(pcd)
        del pcd
        vis.destroy_window()

        # 再次检查当前Python进程的资源使用情况（处理后）
        process = psutil.Process()
        print(f"内存使用（处理后）: {process.memory_info().rss / (1024 ** 3):.2f} MB")
        print(f"CPU时间（处理后）: {process.cpu_times().user} 秒")

    # 随机展示一个可视化窗口
    if pcd_files:
        random_pcd_file = random.choice(pcd_files)
        print(f"随机展示文件: {random_pcd_file}")
        random_pcd_path = os.path.join(source_folder, random_pcd_file)
        random_pcd = o3d.io.read_point_cloud(random_pcd_path)

        # 创建可视化窗口
        vis = o3d.visualization.Visualizer()
        vis.create_window()

        # 添加点云到可视化窗口
        vis.add_geometry(random_pcd)

        # 获取视图控制对象
        view_control = vis.get_view_control()

        # 设置后视图的相机参数
        view_control.set_front([0, 1, 0])  # 设置视图方向为后视图
        view_control.set_lookat([0, 0, 0])  # 设置视点位置
        view_control.set_up([0, 0, 1])  # 设置上方向
        view_control.set_zoom(0.8)  # 设置缩放比例

        # 运行可视化窗口
        vis.run()
        vis.destroy_window()


if __name__ == "__main__":
    process_pcd_files()

'''
import open3d as o3d
import numpy as np
from PIL import Image
import os
import random
import psutil

# 定义源文件夹和目标文件夹路径
source_folder = r"G:\CloudData\PCloud\CCCloudMSExpand"
target_folder = r"G:\CloudData\PCloud\HouShiTuXuanRanJPG"

# 确保目标文件夹存在
if not os.path.exists(target_folder):
    os.makedirs(target_folder)

# 获取源文件夹内所有PCD文件
pcd_files = [f for f in os.listdir(source_folder) if f.endswith('.pcd')]

# 遍历所有PCD文件
for i, pcd_file in enumerate(pcd_files):
    print(f"正在处理文件: {pcd_file} ({i+1}/{len(pcd_files)})")  # 显示当前处理的文件

    # 检查当前Python进程的资源使用情况
    process = psutil.Process()
    print(f"内存使用（处理前）: {process.memory_info().rss / (1024 ** 3):.2f} MB")
    print(f"CPU时间（处理前）: {process.cpu_times().user} 秒")

    # 读取PCD文件
    pcd_file_path = os.path.join(source_folder, pcd_file)
    pcd = o3d.io.read_point_cloud(pcd_file_path)

    # 检查点云是否为空
    if pcd.is_empty():
        print(f"警告：{pcd_file} 是空的点云，跳过此文件。")
        continue

    # 创建新的可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False)  # 创建不可见的窗口

    # 添加点云到可视化窗口
    vis.add_geometry(pcd)

    # 获取视图控制对象
    view_control = vis.get_view_control()

    # 设置后视图的相机参数
    view_control.set_front([0, 1, 0])  # 设置视图方向为后视图
    view_control.set_lookat([0, 0, 0])  # 设置视点位置
    view_control.set_up([0, 0, 1])     # 设置上方向
    view_control.set_zoom(0.8)          # 设置缩放比例

    # 设置点的大小
    point_size = 0.1  # 可以根据需要调整点的大小
    render_option = vis.get_render_option()
    render_option.point_size = point_size

    # 渲染并保存图像
    vis.update_geometry(pcd)
    vis.poll_events()
    vis.update_renderer()
    image = vis.capture_screen_float_buffer()

    # 检查图像是否为空
    if np.all(image == np.array([1, 1, 1])):
        print(f"警告：{pcd_file} 渲染结果为空，可能点云不可见。")
        continue

    # 将图像转换为PIL图像并保存为JPG文件
    image = (255 * np.asarray(image)).astype(np.uint8)
    img = Image.fromarray(image, "RGB")
    save_path = os.path.join(target_folder, pcd_file.replace('.pcd', '.jpg'))
    img.save(save_path)  # 保存为JPG文件

    # 关闭并销毁可视化窗口
    vis.destroy_window()

# 随机展示一个可视化窗口
if pcd_files:
    random_pcd_file = random.choice(pcd_files)
    print(f"随机展示文件: {random_pcd_file}")
    random_pcd_path = os.path.join(source_folder, random_pcd_file)
    random_pcd = o3d.io.read_point_cloud(random_pcd_path)

    # 创建可视化窗口
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # 添加点云到可视化窗口
    vis.add_geometry(random_pcd)

    # 获取视图控制对象
    view_control = vis.get_view_control()

    # 设置后视图的相机参数
    view_control.set_front([0, 1, 0])  # 设置视图方向为后视图
    view_control.set_lookat([0, 0, 0])  # 设置视点位置
    view_control.set_up([0, 0, 1])     # 设置上方向
    view_control.set_zoom(0.8)          # 设置缩放比例

    # 运行可视化窗口
    vis.run()
    vis.destroy_window()
    '''

