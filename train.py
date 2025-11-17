import sys
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
if __name__ == '__main__':

    #model = YOLO('yolov8n-seg.pt')
    model = YOLO(r'/root/workspace/LHE-YOLO/selfyaml/YOLO-MFDS.yaml')  # 地址改成自己的

    model.train(data=r'/root/workspace/BCCD-YOLO/BCCD.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                batch=4,
                optimizer='AdamW',
                lr0=0.001,
                 weight_decay=0.05,
                 augment=True,
                 mixup=0.1,  # 对医学图像有益
                 copy_paste=0.1 , # 对细胞检测有益
                 project='run2/YOLO-MFDS',
                 amp=False,
                 name='BCCD',#看下是不是和50lun一样的结果，忘记那个数据了，如果这个一样的，之后都按照这个来，如果不是的话，看下F:\ketixiangmushuju\CloudData\train-val-test这个数据
                )




