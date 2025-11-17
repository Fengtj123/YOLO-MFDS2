#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/2/26 13:37
# @Author  : Fengtj
# @File    : jsontotxt.py
# @Software: win10 yolov11 cuda11.8 python3.10

import os
import json
from PIL import Image
import re

def clean_filename(filename):
    """
    清理文件名中的特殊字符和多余的空格。
    """
    # 去除文件名中的非法字符
    cleaned_filename = re.sub(r'[<>:"/\\|?*\[\]]', '', filename)
    # 替换文件名中的空格为下划线
    cleaned_filename = cleaned_filename.replace(' ', '_')
    return cleaned_filename

def json_to_yolo(json_path, txt_path, class_mapping, image_root):
    """
    将 JSON 文件转换为 YOLO 分割任务的 TXT 格式。
    :param json_path: JSON 文件路径
    :param txt_path: 输出 TXT 文件路径
    :param class_mapping: 类别名称到类别索引的映射字典
    :param image_root: 图片文件的根目录
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)

    # 获取图片文件名并清理
    image_filename = json_data.get('imagePath')
    if not image_filename:
        print(f"警告：JSON 文件中未找到 imagePath，跳过 {json_path}")
        return

    cleaned_filename = clean_filename(image_filename)

    # 拼接完整的图片路径
    image_path = os.path.join(image_root, cleaned_filename)
    image_path = os.path.normpath(image_path)  # 规范化路径

    # 打印调试信息
    print(f"尝试加载图片：{image_path}")

    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"警告：文件不存在 {image_path}")
        return

    # 尝试加载图片以获取宽度和高度
    try:
        image = Image.open(image_path)
        img_width, img_height = image.size
    except Exception as e:
        print(f"警告：无法加载图片 {image_path}，错误：{e}")
        return

    # 打开 TXT 文件进行写入
    with open(txt_path, 'w') as txt_file:
        for shape in json_data.get('shapes', []):
            label = shape.get('label')
            if label not in class_mapping:
                print(f"警告：类别 '{label}' 未在类别映射中找到，跳过该对象。")
                continue

            class_id = class_mapping[label]
            points = shape.get('points', [])

            normalized_coords = []
            for point in points:
                x, y = point
                normalized_x = x / img_width
                normalized_y = y / img_height
                normalized_coords.extend([normalized_x, normalized_y])

            txt_file.write(f"{class_id} {' '.join(map(str, normalized_coords))}\n")

    print(f"JSON 文件 {json_path} 已成功转换为 YOLO 格式的 TXT 文件 {txt_path}")

if __name__ == '__main__':
    # 类别映射
    class_mapping = {
        "vamp": 0,
        "sole": 1
    }

    # 源 JSON 文件夹路径
    json_folder = r"G:\ultralytics_Transformer_YoloV110\ultralytics-rub\datasets\vampsole3030\json"
    # 目标 TXT 文件夹路径
    txt_folder = r"G:\ultralytics_Transformer_YoloV110\ultralytics-rub\datasets\vampsole3030\txt"
    # 图片文件的根目录
    image_root = r"G:\ultralytics_Transformer_YoloV110\ultralytics-rub\datasets\vampsole3030\images"

    # 创建 TXT 文件夹（如果不存在）
    if not os.path.exists(txt_folder):
        os.makedirs(txt_folder)

    # 遍历 JSON 文件夹中的所有文件
    for json_file in os.listdir(json_folder):
        if json_file.endswith('.json'):
            json_path = os.path.join(json_folder, json_file)
            txt_path = os.path.join(txt_folder, json_file.replace('.json', '.txt'))
            json_to_yolo(json_path, txt_path, class_mapping, image_root)

    print("所有 JSON 文件已成功转换为 YOLO 格式的 TXT 文件。")