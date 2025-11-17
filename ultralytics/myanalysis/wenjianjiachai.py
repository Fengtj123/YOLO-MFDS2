#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/3/2 13:02
# @Author  : Fengtj
# @File    : wenjianjiachai.py  文件夹内的数据量太多了，将25000个数据转到新的文件夹中方便使用
# @Software: win10 yolov11 cuda11.8 python3.10


import os
import shutil

# 设置文件夹路径
source_folder_A = r"G:\CloudData\datas50000\imagezengqiang"
source_folder_B = r"G:\CloudData\datas50000\labelszengqiang"
target_folder_C = r"G:\CloudData\datas50000\image25000"
target_folder_D = r"G:\CloudData\datas50000\labels25000"

# 检查并创建目标文件夹（如果不存在）
if not os.path.exists(target_folder_C):
    os.makedirs(target_folder_C)
    print(f"已创建文件夹：{target_folder_C}")

if not os.path.exists(target_folder_D):
    os.makedirs(target_folder_D)
    print(f"已创建文件夹：{target_folder_D}")

# 获取文件列表并排序
files_A = sorted(os.listdir(source_folder_A))[:25000]
files_B = sorted(os.listdir(source_folder_B))[:25000]

# 剪切文件到目标文件夹
for file in files_A:
    source_path = os.path.join(source_folder_A, file)
    target_path = os.path.join(target_folder_C, file)
    shutil.move(source_path, target_path)

for file in files_B:
    source_path = os.path.join(source_folder_B, file)
    target_path = os.path.join(target_folder_D, file)
    shutil.move(source_path, target_path)

print("文件剪切完成！")