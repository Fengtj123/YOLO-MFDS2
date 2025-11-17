#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/16 19:24
# @Author  : Fengtj
# @File    : binarytoascii.py
# @Software: win10 yolov11 cuda11.8 python3.10

import open3d as o3d

# 读取binary格式的PCD文件
pcd = o3d.io.read_point_cloud("G:\CloudData\PCloud\CCCloudMS\Xiedi_0.pcd")

# 将点云数据写入ASCII格式的PCD文件
o3d.io.write_point_cloud("G:\CloudData\PCloud\CCCloudMS\Xiedi_1.pcd", pcd, write_ascii=True)