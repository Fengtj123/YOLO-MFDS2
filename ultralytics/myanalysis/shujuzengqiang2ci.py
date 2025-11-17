import time
import random
import cv2
import os
import numpy as np
from skimage.util import random_noise
import base64
import json
import re
from copy import deepcopy

# 图像均为cv2读取
class DataAugmentForObjectDetection():
    def __init__(self, change_light_rate=0.5,
                 add_noise_rate=0.5, random_point=0.5, flip_rate=0.5, shift_rate=0.5, 
                 rand_point_percent=0.03,
                 colorJitter_rate=0.5, randomMask_rate=0.5, noisePerturbation_rate=0.5,
                 is_addNoise=True, is_changeLight=True, is_random_point=True, 
                 is_shift_pic_bboxes=True, is_filp_pic_bboxes=True, 
                 is_colorJitter=True, is_randomMask=True, is_noisePerturbation=True):
        # 配置各个操作的属性
        self.change_light_rate = change_light_rate
        self.add_noise_rate = add_noise_rate
        self.random_point = random_point
        self.flip_rate = flip_rate
        self.shift_rate = shift_rate
        self.rand_point_percent = rand_point_percent
        self.colorJitter_rate = colorJitter_rate
        self.randomMask_rate = randomMask_rate
        self.noisePerturbation_rate = noisePerturbation_rate

        # 是否使用某种增强方式
        self.is_addNoise = is_addNoise
        self.is_changeLight = is_changeLight
        self.is_random_point = is_random_point
        self.is_filp_pic_bboxes = is_filp_pic_bboxes
        self.is_shift_pic_bboxes = is_shift_pic_bboxes
        self.is_colorJitter = is_colorJitter
        self.is_randomMask = is_randomMask
        self.is_noisePerturbation = is_noisePerturbation

    # 加噪声
    def _addNoise(self, img):
        np.random.seed(int(time.time()))  # 设置numpy的随机种子
        return random_noise(img) * 255

    # 调整亮度
    def _changeLight(self, img):
        alpha = random.uniform(0.8, 1.2)
        blank = np.zeros(img.shape, img.dtype)
        return cv2.addWeighted(img, alpha, blank, 1 - alpha, 0)

    # 随机的改变点的值
    def _addRandPoint(self, img):
        percent = self.rand_point_percent
        num = int(percent * img.shape[0] * img.shape[1])
        for i in range(num):
            rand_x = random.randint(0, img.shape[0] - 1)
            rand_y = random.randint(0, img.shape[1] - 1)
            if random.randint(0, 1) == 0:
                img[rand_x, rand_y] = 0
            else:
                img[rand_x, rand_y] = 255
        return img

    # 平移
    def _shift_pic_bboxes(self, img, json_info):
        # ---------------------- 平移图像 ----------------------
        h, w, _ = img.shape
        x_min = w
        x_max = 0
        y_min = h
        y_max = 0

        shapes = json_info['shapes']
        for shape in shapes:
            points = np.array(shape['points'])
            x_min = min(x_min, points[:, 0].min())
            y_min = min(y_min, points[:, 1].min())
            x_max = max(x_max, points[:, 0].max())
            y_max = max(y_max, points[:, 1].max())

        d_to_left = x_min  # 包含所有目标框的最大左移动距离
        d_to_right = w - x_max  # 包含所有目标框的最大右移动距离
        d_to_top = y_min  # 包含所有目标框的最大上移动距离
        d_to_bottom = h - y_max  # 包含所有目标框的最大下移动距离

        x = random.uniform(-(d_to_left - 1) / 3, (d_to_right - 1) / 3)
        y = random.uniform(-(d_to_top - 1) / 3, (d_to_bottom - 1) / 3)

        M = np.float32([[1, 0, x], [0, 1, y]])  # x为向左或右移动的像素值,正为向右负为向左; y为向上或者向下移动的像素值,正为向下负为向上
        shift_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

        # ---------------------- 平移boundingbox ----------------------
        for shape in shapes:
            for p in shape['points']:
                p[0] += x
                p[1] += y
        return shift_img, json_info

    # 镜像
    def _filp_pic_bboxes(self, img, json_info):
        # ---------------------- 翻转图像 ----------------------
        h, w, _ = img.shape

        sed = random.random()

        if 0 < sed < 0.33:  # 0.33的概率水平翻转，0.33的概率垂直翻转,0.33是对角反转
            flip_img = cv2.flip(img, 0)  # _flip_x
            inver = 0
        elif 0.33 < sed < 0.66:
            flip_img = cv2.flip(img, 1)  # _flip_y
            inver = 1
        else:
            flip_img = cv2.flip(img, -1)  # flip_x_y
            inver = -1

        # ---------------------- 调整boundingbox ----------------------
        shapes = json_info['shapes']
        for shape in shapes:
            for p in shape['points']:
                if inver == 0:
                    p[1] = h - p[1]
                elif inver == 1:
                    p[0] = w - p[0]
                elif inver == -1:
                    p[0] = w - p[0]
                    p[1] = h - p[1]

        return flip_img, json_info

    # 颜色抖动
    def _colorJitter(self, img):
        # 随机调整亮度
        alpha = random.uniform(0.5, 1.5)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)

        # 随机调整对比度
        alpha = random.uniform(0.5, 1.5)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)

        # 随机调整饱和度
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 1] = hsv[:, :, 1] * random.uniform(0.5, 1.5)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # 随机调整色调
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = hsv[:, :, 0] * random.uniform(0.5, 1.5)
        hsv[:, :, 0] = np.clip(hsv[:, :, 0], 0, 179)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        return img

    # 随机遮挡
    def _randomMask(self, img):
        height, width, _ = img.shape
        mask_height = random.randint(10, 50)
        mask_width = random.randint(10, 50)
        x = random.randint(0, width - mask_width)
        y = random.randint(0, height - mask_height)
        img[y:y + mask_height, x:x + mask_width] = 0
        return img

    # 噪声扰动
    def _noisePerturbation(self, img):
        noise_type = random.choice(['gaussian', 'salt_pepper'])
        if noise_type == 'gaussian':
            mean = 0
            var = random.uniform(0.001, 0.01)
            sigma = var ** 0.5
            gauss = np.random.normal(mean, sigma, img.shape)
            img = img + gauss
            img = np.clip(img, 0, 255)
        elif noise_type == 'salt_pepper':
            s_vs_p = 0.5
            amount = random.uniform(0.01, 0.05)
            out = np.copy(img)
            # Salt mode
            num_salt = np.ceil(amount * img.size * s_vs_p)
            coords = [np.random.randint(0, i, int(num_salt)) for i in img.shape[:2]]  # 限制在图像宽度和高度范围内
            out[coords[0], coords[1]] = 255
            # Pepper mode
            num_pepper = np.ceil(amount * img.size * (1. - s_vs_p))
            coords = [np.random.randint(0, i, int(num_pepper)) for i in img.shape[:2]]  # 限制在图像宽度和高度范围内
            out[coords[0], coords[1]] = 0
            img = out
        return img

    # 图像增强方法
    def dataAugment(self, img, dic_info):
        # 随机选择3种增强方法
        available_augmentations = [
            self._changeLight,
            self._addNoise,
            self._addRandPoint,
            self._shift_pic_bboxes,
            self._filp_pic_bboxes,
            self._colorJitter,
            self._randomMask,
            self._noisePerturbation
        ]
        selected_augmentations = random.sample(available_augmentations, 3)

        for aug_func in selected_augmentations:
            if aug_func == self._shift_pic_bboxes or aug_func == self._filp_pic_bboxes:
                img, dic_info = aug_func(img, dic_info)
            else:
                img = aug_func(img)

        return img, dic_info


# xml解析工具
class ToolHelper():
    # 从json文件中提取原始标定的信息
    def parse_json(self, path):
        with open(path) as f:
            json_data = json.load(f)
        return json_data

    # 对图片进行字符编码
    def img2str(self, img_name):
        with open(img_name, "rb") as f:
            base64_data = str(base64.b64encode(f.read()))
        match_pattern = re.compile(r'b\'(.*)\'')
        base64_data = match_pattern.match(base64_data).group(1)
        return base64_data

    # 保存图片结果
    def save_img(self, save_path, img):
        cv2.imwrite(save_path, img)

    # 保存json结果
    def save_json(self, file_name, save_folder, dic_info):
        with open(os.path.join(save_folder, file_name), 'w') as f:
            json.dump(dic_info, f, indent=2)


if __name__ == '__main__':
    need_aug_num = 3  # 每张图片需要增强的次数

    toolhelper = ToolHelper()  # 工具

    is_endwidth_dot = True  # 文件是否以.jpg或者png结尾

    dataAug = DataAugmentForObjectDetection()  # 数据增强工具类

    # 写死的文件路径
    source_img_json_path = 'G:/ultralytics_Transformer_YoloV110/ultralytics-rub/datasets/fuyangben100/new-datas1'  # 图片和json文件原始位置
    save_img_json_path = 'G:/ultralytics_Transformer_YoloV110/ultralytics-rub/datasets/fuyangben100/new-datas2'  # 图片增强结果保存文件

    # 如果保存文件夹不存在就创建
    if not os.path.exists(save_img_json_path):
        os.mkdir(save_img_json_path)

    for parent, _, files in os.walk(source_img_json_path):
        files.sort()  # 排序一下
        for file in files:
            if file.endswith('jpg') or file.endswith('png'):  # 如样本是其他格式，需要自行进行补充
                cnt = 0
                pic_path = os.path.join(parent, file)
                json_path = os.path.join(parent, file[:-4] + '.json')
                json_dic = toolhelper.parse_json(json_path)
                # 如果图片是有后缀的
                if is_endwidth_dot:
                    # 找到文件的最后名字
                    dot_index = file.rfind('.')
                    _file_prefix = file[:dot_index]  # 文件名的前缀
                    _file_suffix = file[dot_index:]  # 文件名的后缀
                img = cv2.imread(pic_path)

                while cnt < need_aug_num:  # 继续增强
                    auged_img, json_info = dataAug.dataAugment(deepcopy(img), deepcopy(json_dic))
                    img_name = '{}_{}{}'.format(_file_prefix, cnt + 1, _file_suffix)  # 图片保存的信息
                    img_save_path = os.path.join(save_img_json_path, img_name)
                    toolhelper.save_img(img_save_path, auged_img)  # 保存增强图片

                    json_info['imagePath'] = img_name
                    base64_data = toolhelper.img2str(img_save_path)
                    json_info['imageData'] = base64_data
                    toolhelper.save_json('{}_{}.json'.format(_file_prefix, cnt + 1),
                                         save_img_json_path, json_info)  # 保存json文件
                    print(img_name)
                    cnt += 1