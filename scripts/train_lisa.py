from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data=r'D:\ican\SmartEye\temp_models\traffic_light_data\lisa_yolo\datasets\data.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    name='traffic_light_lisa',
    device='cpu',
    workers=2,
    lr0=0.001,
    cos_lr=True,
    warmup_epochs=2,
    augment=True,
    save=True,
    save_period=10,
    verbose=True
)
print("TRAINING_COMPLETE")
