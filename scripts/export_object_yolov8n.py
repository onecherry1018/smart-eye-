"""导出 YOLOv8n COCO 预训练模型为 ONNX"""
from ultralytics import YOLO
import os
import shutil

print("下载 YOLOv8n COCO 预训练权重...")
model = YOLO("yolov8n.pt")

output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "src", "main", "assets", "models")
os.makedirs(output_dir, exist_ok=True)

print("导出 ONNX (imgsz=640)...")
model.export(format="onnx", imgsz=640, opset=12)

# 移动到 assets/models
src_onnx = "yolov8n.onnx"
dst_onnx = os.path.join(output_dir, "object_yolov8n.onnx")
shutil.move(src_onnx, dst_onnx)

size_kb = os.path.getsize(dst_onnx) / 1024
print(f"[OK] {dst_onnx}  ({size_kb:.0f} KB)")

# 导出 COCO 标签
labels = model.names
labels_path = os.path.join(os.path.dirname(output_dir), "labels", "coco_labels.txt")
os.makedirs(os.path.dirname(labels_path), exist_ok=True)
with open(labels_path, "w", encoding="utf-8") as f:
    for idx, name in labels.items():
        f.write(f"{idx}:{name}\n")
print(f"[OK] {labels_path}")
