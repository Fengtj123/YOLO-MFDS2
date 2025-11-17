#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/23 16:19
# @Author  : Fengtj
# @File    : HouShiTuXuanRanJPGOne.py
# @Software: win10 yolov11 cuda11.8 python3.10

#单个pcd文件渲染为jpg
import open3d as o3d
import numpy as np
from PIL import Image

# 读取PCD文件
pcd_file_path = r"G:\CloudData\PCloud\CCCloudMSExpand\Xiedi_0_1.pcd"
pcd = o3d.io.read_point_cloud(pcd_file_path)

# 创建可视化窗口
vis = o3d.visualization.Visualizer()
vis.create_window()

# 添加点云到可视化窗口
vis.add_geometry(pcd)

# 获取视图控制对象
view_control = vis.get_view_control()

# 设置后视图的相机参数
view_control.set_front([0, 1, 0])  # 设置视图方向为后视图
view_control.set_lookat([0, 0, 0])  # 设置视点位置
view_control.set_up([0, 0, 1])     # 设置上方向
view_control.set_zoom(0.8)          # 设置缩放比例为1:1

# 设置点的大小
point_size = 0.1  # 可以根据需要调整点的大小
render_option = vis.get_render_option()
render_option.point_size = point_size

# 渲染并保存图像
vis.update_geometry(pcd)
vis.poll_events()
vis.update_renderer()
image = vis.capture_screen_float_buffer()

# 将图像转换为PIL图像并保存为JPG文件
image = (255 * np.asarray(image)).astype(np.uint8)
img = Image.fromarray(image, "RGB")
save_path = r"G:\CloudData\PCloud\HouShiTuXuanRanJPG\Xiedi_0_1.jpg"
img.save(save_path)  # 保存为JPG文件

# 关闭可视化窗口
vis.destroy_window()
