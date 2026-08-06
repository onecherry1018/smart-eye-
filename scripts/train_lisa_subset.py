from ultralytics import YOLO
import shutil, random, os
from pathlib import Path

base = Path(r'D:\ican\SmartEye\temp_models\traffic_light_data\lisa_yolo\datasets')
subset_dir = Path(r'D:\ican\SmartEye\temp_models\traffic_light_data\lisa_subset')

# Clean previous subset
if subset_dir.exists():
    shutil.rmtree(subset_dir)

for split in ['train', 'val']:
    src_img = base / split / 'images'
    src_lbl = base / split / 'labels'
    dst_img = subset_dir / split / 'images'
    dst_lbl = subset_dir / split / 'labels'
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    imgs = sorted(src_img.glob('*.jpg')) + sorted(src_img.glob('*.png'))
    n = 5000 if split == 'train' else 1000

    if len(imgs) > n:
        selected = random.sample(imgs, n)
    else:
        selected = imgs

    for img in selected:
        shutil.copy2(img, dst_img / img.name)
        lbl = src_lbl / f'{img.stem}.txt'
        if lbl.exists():
            shutil.copy2(lbl, dst_lbl / lbl.name)

    print(f'{split}: {len(list(dst_img.iterdir()))} 张')

# Copy test set as-is
shutil.copytree(base / 'test', subset_dir / 'test')

# Write data.yaml
yaml_content = f"""path: {subset_dir.as_posix()}
train: train/images
val: val/images
test: test/images
nc: 1
names:
  0: traffic_light
"""
(subset_dir / 'data.yaml').write_text(yaml_content)
print('data.yaml written')
print('开始训练...')

model = YOLO('yolov8n.pt')
model.train(
    data=str(subset_dir / 'data.yaml'),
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
    verbose=True,
    exist_ok=True
)
print("TRAINING_COMPLETE")
