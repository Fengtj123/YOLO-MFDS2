#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/2 11:18
# @Author  : Fengtj
# @File    : Cloud3Dto2DAnother.py  另一个角度的图像转换
# @Software: win10 yolov11 cuda11.8 python3.10

##X-Z轴
import open3d as o3d
import matplotlib.pyplot as plt
import numpy as np
import os

# 定义PCD文件所在文件夹路径
pcd_folder = r"G:\CloudData\PCloud\CCCloudMSExpand"
# 定义图片保存的文件夹路径
save_folder = r"G:\CloudData\PCloud\P3DTo2DAnother"

# 如果保存图片的文件夹不存在，则创建它
if not os.path.exists(save_folder):
    os.makedirs(save_folder)

# 遍历PCD文件所在文件夹中的所有文件
for file in os.listdir(pcd_folder):
    if file.endswith('.pcd'):
        # 构建完整的PCD文件路径
        pcd_file_path = os.path.join(pcd_folder, file)
        print(f"正在处理PCD文件: {pcd_file_path}")
        # 读取PCD文件
        pcd = o3d.io.read_point_cloud(pcd_file_path)
        # 获取点云的坐标数据
        points = np.asarray(pcd.points)

        # 提取X和Z坐标
        x = points[:, 0]
        z = points[:, 2]

        # 绘制散点图
        plt.scatter(x, z)
        plt.xlabel('X')
        plt.ylabel('Z')
        plt.title('X-Z view of point cloud')

        # 构建保存图片的文件名（这里使用原文件名去掉后缀加上.png作为保存的图片名，可按需调整）
        save_file_name = os.path.splitext(file)[0] + '.png'
        save_file_path = os.path.join(save_folder, save_file_name)

        # 保存图片
        plt.savefig(save_file_path)
        print(f"已将对应的X-Z轴图片保存至: {save_file_path}")
        # 关闭当前绘图，以便下一次循环绘制新的图
        plt.close()