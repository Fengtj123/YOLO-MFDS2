import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/Br35h/yolo11-SlimNec2-C3k2DFF1/weights/best.pt')
    model.val(data='/root/workspace/Br35h-YOLO/br35h.yaml',
              imgsz=640,
              batch=4,
              split='train',
              workers=0,
              device='',
              project='runs/val',
              name='yolo11-Br35h-SlimNec2-C3k2DFF1'
              )
