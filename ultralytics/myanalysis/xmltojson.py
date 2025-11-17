import os
import xml.etree.ElementTree as ET

# 定义路径
image_folder = r"G:/ultralytics_Transformer_YoloV110/ultralytics-rub/datasets/BCCD_Dataset-master/BCCD/JPEGImages"
xml_folder = r"G:/ultralytics_Transformer_YoloV110/ultralytics-rub/datasets/BCCD_Dataset-master/BCCD/Annotations"
output_folder = r"G:/ultralytics_Transformer_YoloV110/ultralytics-rub/datasets/BCCD-YOLO"

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

# 用于存储类别
classes = set()

# 转换函数
def convert(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh

# 遍历XML文件
for xml_file in os.listdir(xml_folder):
    if xml_file.endswith(".xml"):
        tree = ET.parse(os.path.join(xml_folder, xml_file))
        root = tree.getroot()

        # 获取图片尺寸
        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)

        # 创建YOLO格式的文件
        txt_file = os.path.join(output_folder, xml_file.replace(".xml", ".txt"))
        with open(txt_file, "w") as out_file:
            for obj in root.iter("object"):
                class_name = obj.find("name").text
                classes.add(class_name)

                # 获取bndbox坐标
                bndbox = obj.find("bndbox")
                if bndbox is None:
                    print(f"Warning: No 'bndbox' found in {xml_file}")
                    continue

                xmin = int(bndbox.find("xmin").text)
                ymin = int(bndbox.find("ymin").text)
                xmax = int(bndbox.find("xmax").text)
                ymax = int(bndbox.find("ymax").text)

                # 转换为YOLO格式
                x, y, w, h = convert((width, height), (xmin, xmax, ymin, ymax))

                # 写入文件
                class_id = list(classes).index(class_name)
                out_file.write(f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")

# 生成classes.txt文件
with open(os.path.join(output_folder, "classes.txt"), "w") as f:
    for class_name in sorted(classes):
        f.write(class_name + "\n")

print("转换完成！")