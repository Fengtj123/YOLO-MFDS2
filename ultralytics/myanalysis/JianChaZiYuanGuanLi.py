#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2024/12/23 15:59
# @Author  : Fengtj
# @File    : JianChaZiYuanGuanLi.py
# @Software: win10 yolov11 cuda11.8 python3.10
# 获取内存信息
import psutil
mem = psutil.virtual_memory()

# 打印内存使用情况
print(f"总内存: {mem.total / (1024**3):.2f} GB")
print(f"已使用内存: {mem.used / (1024**3):.2f} GB")
print(f"可用内存: {mem.available / (1024**3):.2f} GB")
print(f"内存使用百分比: {mem.percent}%")