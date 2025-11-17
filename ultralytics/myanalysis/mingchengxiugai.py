#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Author  : Fengtj
# @File    : mingchengxiugai.py 对json文件和image文件相应的进行名称的修改
# @Software: win10 yolov11 cuda11.8 python3.10

import os
import json

def rename_images_and_json(image_folder, json_folder):
    """
    重命名图片文件和 JSON 文件，并更新 JSON 文件中的 imagePath。
    :param image_folder: 图片文件夹路径
    :param json_folder: JSON 文件夹路径
    """
    # 获取图片文件列表和 JSON 文件列表
    image_files = sorted([f for f in os.listdir(image_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    json_files = sorted([f for f in os.listdir(json_folder) if f.lower().endswith('.json')])

    # 确保图片文件和 JSON 文件数量一致
    if len(image_files) != len(json_files):
        print("警告：图片文件和 JSON 文件数量不一致。")
        return

    # 重命名图片文件和 JSON 文件
    for idx, (image_file, json_file) in enumerate(zip(image_files, json_files), start=1):
        # 重命名图片文件
        old_image_path = os.path.join(image_folder, image_file)
        new_image_name = f"{idx}.jpg"  # 假设所有图片都重命名为 .jpg 格式
        new_image_path = os.path.join(image_folder, new_image_name)
        os.rename(old_image_path, new_image_path)
        print(f"图片文件 {old_image_path} 已重命名为 {new_image_path}")

        # 重命名 JSON 文件
        old_json_path = os.path.join(json_folder, json_file)
        new_json_name = f"{idx}.json"
        new_json_path = os.path.join(json_folder, new_json_name)
        os.rename(old_json_path, new_json_path)
        print(f"JSON 文件 {old_json_path} 已重命名为 {new_json_path}")

        # 更新 JSON 文件中的 imagePath
        with open(new_json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

        json_data['imagePath'] = new_image_name  # 更新 imagePath 为新的数字文件名
        with open(new_json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=4)
        print(f"JSON 文件 {new_json_path} 中的 imagePath 已更新为 {new_image_name}")

    print("所有图片文件和 JSON 文件已成功重命名并更新。")

if __name__ == '__main__':
    # 图片文件夹路径
    image_folder = r"G:\ultralytics_Transformer_YoloV110\ultralytics-rub\datasets\vamp-sole-datas\images"
    # JSON 文件夹路径
    json_folder = r"G:\ultralytics_Transformer_YoloV110\ultralytics-rub\datasets\vamp-sole-datas\json"

    rename_images_and_json(image_folder, json_folder)