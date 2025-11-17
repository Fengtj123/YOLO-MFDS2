#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/2/28 19:37
# @Author  : Fengtj
# @File    : shujuzengqiangimgsz.py   数据增强，同时保证所需的imgsz是或者其他模型可用（yolo：640×640）
# @Software: win10 yolov11 cuda11.8 python3.10

import cv2
import os
import random
from PIL import Image
import numpy as np
import imgaug as ia
from imgaug import augmenters as iaa


# 定义数据增强方法
def get_augmentations():
    augmentations = [
        iaa.Fliplr(1.0),  # 水平翻转
        iaa.Flipud(1.0),  # 垂直翻转
        iaa.Affine(rotate=(-25, 25)),  # 随机旋转
        iaa.Affine(scale=(0.5, 1.5)),  # 随机缩放
        iaa.Add((-40, 40)),  # 随机改变亮度
        iaa.GaussianBlur(sigma=(0, 3.0)),  # 高斯模糊
        iaa.AdditiveGaussianNoise(scale=(0, 0.1 * 255)),  # 添加高斯噪声
        iaa.LinearContrast((0.5, 2.0)),  # 随机对比度调整
        iaa.Sharpen(alpha=(0, 1.0), lightness=(0.75, 1.5)),  # 锐化
        iaa.Affine(shear=(-16, 16)),  # 随机剪切
        iaa.PerspectiveTransform(scale=(0.01, 0.1)),  # 随机透视变换
        iaa.ElasticTransformation(alpha=(0, 5.0), sigma=0.25),  # 弹性变换
        iaa.AddToHueAndSaturation((-20, 20)),  # 随机改变色度和饱和度
        iaa.PiecewiseAffine(scale=(0.01, 0.05)),  # 逐块仿射变换
        iaa.Dropout(p=(0, 0.2)),  # 随机丢弃像素
        iaa.CoarseDropout(0.02, size_percent=0.5),  # 粗糙丢弃
        iaa.SaltAndPepper(0.1),  # 随机添加椒盐噪声
        iaa.AveragePooling(kernel_size=(2, 2)),  # 平均池化
        iaa.MaxPooling(kernel_size=(2, 2)),  # 最大池化
        iaa.MedianPooling(kernel_size=(3, 3)),  # 中值池化
        iaa.EdgeDetect(alpha=(0, 1.0)),  # 边缘检测
        iaa.ChangeColorspace(from_colorspace="RGB", to_colorspace="GRAY")  # 转换为灰度图
    ]
    return augmentations


# 创建文件夹B（如果不存在）
output_folder = "G:/CloudData/SoleIntervene/detect/shujuzengqiang640"
os.makedirs(output_folder, exist_ok=True)

# 遍历文件夹A中的图片
input_folder = "G:/CloudData/SoleIntervene/detect/dataimage"
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
        # 打开图片
        image_path = os.path.join(input_folder, filename)
        image = Image.open(image_path)

        # 将Pillow图片对象转换为NumPy数组
        image = np.array(image)

        # 随机选择20个数据增强方法
        augmentations = get_augmentations()
        selected_augmentations = random.sample(augmentations, 20)

        # 应用数据增强
        for i, aug in enumerate(selected_augmentations):
            augmented_image = aug.augment_image(image)
            output_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_aug_{i}.png")

            # 使用OpenCV调整图像大小为416x416
            augmented_image_resized = cv2.resize(augmented_image, (640, 640))

            # 保存调整大小后的图像
            cv2.imwrite(output_path, cv2.cvtColor(augmented_image_resized, cv2.COLOR_RGB2BGR))

print("数据增强完成！")