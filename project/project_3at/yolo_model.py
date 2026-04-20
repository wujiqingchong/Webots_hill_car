import torch
import cv2
import numpy as np

# 在 enjoy() 或者 Env 类中加载 YOLOv5/v8

def process_camera_yolo(self):
    raw_image = self.camera.getImage()
    if raw_image is None: return

    # 1. 转换图像
    img_bgra = np.frombuffer(raw_image, dtype=np.uint8).reshape(
        (self.camera_height, self.camera_width, 4)
    )
    img_bgr = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2BGR)

    # 2. YOLOv8 推理
    # verbose=False 可以让控制台干净点，不打印那一堆检测耗时
    results = self.yolo_model(img_bgr, verbose=False)

    # 3. YOLOv8 解析结果
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf > 0.5:
                cls_id = int(box.cls[0])
                label = self.yolo_model.names[cls_id]
                print(f"检测到物体: {label} 置信度: {conf:.2f}")