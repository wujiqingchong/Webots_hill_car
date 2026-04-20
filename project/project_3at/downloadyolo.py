from ultralytics import YOLO

# 在 __init__ 中
yolo_model = YOLO('yolov8s.pt') # 第一次运行会自动下载
print("YOLOv8 下载并加载成功！")