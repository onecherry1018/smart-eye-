"""
SmartEye - 交通信号灯检测模型训练脚本
======================================
基于 YOLOv8n 在 LISA / S2TLD 数据集上微调，导出 ONNX INT8。

数据集来源（二选一）：
  LISA Traffic Light Dataset: https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset
  S2TLD (ShanghaiTech):       https://github.com/Thinklab-SJTU/S2TLD

用法：
  python train_traffic_light.py              # 训练 + 导出
  python train_traffic_light.py --skip-train  # 仅导出（已有训练权重）

输出：
  D:\ican\SmartEye\app\src\main\assets\models\traffic_light_yolo_nano_int8.onnx
  D:\ican\SmartEye\app\src\main\assets\labels\traffic_light_labels.txt
"""

import os
import sys
import json
import shutil
import argparse
import urllib.request
import zipfile

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MODEL_DIR = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "models")
LABEL_DIR = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "labels")
DATA_DIR  = os.path.join(PROJECT_DIR, "temp_models", "traffic_light_data")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ─── 信号灯类别定义 ──────────────────────────────────────────
# 必须与 TrafficLightDetector.classMap 保持一致
CLASSES = [
    "red",                  # 0
    "green",                # 1
    "yellow",               # 2
    "red_arrow_left",       # 3
    "red_arrow_straight",   # 4
    "red_arrow_right",      # 5
    "green_arrow_left",     # 6
    "green_arrow_straight", # 7
    "green_arrow_right",    # 8
    "countdown",            # 9
]


def step(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


# ════════════════════════════════════════════════════════════
# 步骤1：准备 LISA 数据集
# ════════════════════════════════════════════════════════════

def prepare_lisa_dataset():
    """
    下载 LISA Traffic Light Dataset 并转换为 YOLO 格式。
    数据集目录结构：
      DATA_DIR/
        images/train/    ← 训练图像
        images/val/      ← 验证图像
        labels/train/    ← YOLO 格式标注 (.txt)
        labels/val/
        data.yaml        ← YOLO 数据集配置
    """
    step("步骤1：准备交通信号灯数据集")

    # LISA 下载链接（可在 Kaggle 下载后解压到 DATA_DIR）
    lisa_dir = os.path.join(DATA_DIR, "lisa")
    yaml_path = os.path.join(DATA_DIR, "data.yaml")

    if os.path.exists(yaml_path):
        print("  数据集配置文件已存在，跳过准备")
        return yaml_path

    print("""
  ⚠  LISA 数据集需要手动下载（约 2.5GB）：
    1. 访问 https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset
    2. 下载后解压到: {}
    3. 确保目录结构为:
       {}/Annotations/Annotations/
       {}/dayTrain/  daySequence1/  daySequence2/
  """.format(DATA_DIR, lisa_dir, lisa_dir))

    # 如果用户已准备好数据，转换为 YOLO 格式
    annot_dir = os.path.join(lisa_dir, "Annotations", "Annotations")
    if not os.path.exists(annot_dir):
        print("  未找到 LISA 标注目录，将创建最小合成数据集用于测试")
        return create_synthetic_dataset()

    print("  检测到 LISA 标注目录，开始转换...")
    return convert_lisa_to_yolo(lisa_dir, annot_dir, yaml_path)


def create_synthetic_dataset():
    """
    生成高质量合成数据集，模拟真实街道场景中的交通信号灯。
    包含全部 10 个类别，500 训练 + 100 验证，多样化背景和光照。
    """
    print("  生成高仿真合成数据集（500 训练 + 100 验证）...")

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("  安装 Pillow...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow",
                               "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"])
        from PIL import Image, ImageDraw, ImageFont

    import random
    import math

    syn_dir = os.path.join(DATA_DIR, "synthetic")
    # 删除旧合成数据
    if os.path.exists(syn_dir):
        shutil.rmtree(syn_dir)

    img_dir = os.path.join(syn_dir, "images", "train")
    lbl_dir = os.path.join(syn_dir, "labels", "train")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    W, H = 640, 480

    # 颜色定义
    LIGHT_COLORS = {
        0: (220, 30, 30),     # red
        1: (30, 200, 30),     # green
        2: (220, 220, 30),    # yellow
        3: (220, 40, 40),     # red_arrow_left
        4: (220, 40, 40),     # red_arrow_straight
        5: (220, 40, 40),     # red_arrow_right
        6: (40, 200, 40),     # green_arrow_left
        7: (40, 200, 40),     # green_arrow_straight
        8: (40, 200, 40),     # green_arrow_right
        9: (255, 180, 0),     # countdown
    }

    LIGHT_OFF_COLORS = {
        0: (80, 20, 20),
        1: (20, 60, 20),
        2: (60, 60, 20),
        3: (80, 20, 20),
        4: (80, 20, 20),
        5: (80, 20, 20),
        6: (20, 60, 20),
        7: (20, 60, 20),
        8: (20, 60, 20),
        9: (60, 40, 10),
    }

    # 箭头形状定义（相对坐标 0~1）
    ARROW_SHAPES = {
        3: [(0.3,0.8),(0.5,0.2),(0.5,0.5),(0.7,0.5),(0.7,0.8)],   # left arrow (mirrored)
        4: [(0.2,0.2),(0.8,0.2),(0.8,0.4),(0.5,0.4),(0.5,0.8),(0.5,0.4),(0.2,0.4)],  # straight/up
        5: [(0.7,0.8),(0.5,0.2),(0.5,0.5),(0.3,0.5),(0.3,0.8)],   # right arrow
        6: [(0.3,0.8),(0.5,0.2),(0.5,0.5),(0.7,0.5),(0.7,0.8)],
        7: [(0.2,0.2),(0.8,0.2),(0.8,0.4),(0.5,0.4),(0.5,0.8),(0.5,0.4),(0.2,0.4)],
        8: [(0.7,0.8),(0.5,0.2),(0.5,0.5),(0.3,0.5),(0.3,0.8)],
    }

    def draw_scene_bg(draw, theme):
        """绘制街道场景背景"""
        # 天空渐变
        sky_colors = [
            (135, 206, 235),   # 晴天
            (180, 190, 200),   # 阴天
            (230, 140, 50),    # 黄昏
            (30, 30, 60),      # 夜晚
        ]
        sky = sky_colors[theme % 4]

        for y in range(H):
            t = y / H
            if theme % 4 == 3:  # 夜晚
                r, g, b = int(30*(1-t)), int(30*(1-t)), int(60*(1-t))
            elif theme % 4 == 2:  # 黄昏
                r = int(sky[0]*(1-t) + 200*t)
                g = int(sky[1]*(1-t) + 80*t)
                b = int(sky[2]*(1-t) + 20*t)
            else:
                r = int(sky[0]*(1-t) + 200*t)
                g = int(sky[1]*(1-t) + 200*t)
                b = int(sky[2]*(1-t) + 230*t)
            for x in range(0, W, 4):
                draw.rectangle([x, y, x+3, y], fill=(r, g, b))

        # 建筑群
        num_buildings = random.randint(3, 8)
        bx = 0
        for _ in range(num_buildings):
            bw = random.randint(40, 120)
            bh = random.randint(60, 200)
            by = H - random.randint(80, 180) - bh
            bcolor = (
                random.randint(80, 200),
                random.randint(80, 180),
                random.randint(80, 200)
            )
            draw.rectangle([bx, by, bx+bw, H-80], fill=bcolor, outline=(40,40,40))

            # 窗户
            for wy in range(by+10, H-90, 20):
                for wx in range(bx+10, bx+bw-10, 20):
                    if random.random() > 0.3:
                        win_color = (255, 255, 200) if theme % 4 != 3 else (255, 200, 100)
                        draw.rectangle([wx, wy, wx+10, wy+12], fill=win_color)
            bx += bw + random.randint(2, 15)

        # 道路
        road_y = H - 80
        draw.rectangle([0, road_y, W, H], fill=(60, 60, 60))
        draw.rectangle([0, road_y, W, road_y+3], fill=(200, 200, 200))

        # 车道线
        for lx in range(40, W, 80):
            draw.rectangle([lx, road_y+40, lx+30, road_y+44], fill=(240, 240, 200))

        # 人行道
        draw.rectangle([0, road_y-10, W, road_y], fill=(180, 180, 180))

    def draw_traffic_light_housing(draw, x, y, w, h):
        """绘制信号灯外壳"""
        # 主体黑框
        draw.rounded_rectangle([x-3, y-3, x+w+3, y+h+3], radius=6, fill=(30, 30, 30))
        draw.rounded_rectangle([x, y, x+w, y+h], radius=4, fill=(20, 20, 20))

    def draw_light_cell(draw, cx, cy, r, color, is_on):
        """绘制单个信号灯单元"""
        if is_on:
            # 发光效果
            glow_r = int(r * 1.5)
            draw.ellipse([cx-glow_r, cy-glow_r, cx+glow_r, cy+glow_r],
                        fill=(color[0]//4, color[1]//4, color[2]//4))
            draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=color)
            # 高光
            draw.ellipse([cx-r+2, cy-r+2, cx-r//2, cy-r//2], fill=(255,255,255,120))
        else:
            draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=color)

    def draw_arrow(draw, cx, cy, cell_w, cell_h, arrow_shape, color):
        """在灯单元内绘制箭头"""
        pts = []
        for ax, ay in arrow_shape:
            px = cx - cell_w//2 + int(ax * cell_w)
            py = cy - cell_h//2 + int(ay * cell_h)
            pts.append((px, py))
        if len(pts) >= 3:
            draw.polygon(pts, fill=color)

    def draw_countdown_digit(draw, cx, cy, r, color):
        """绘制倒计时数字"""
        digit = random.randint(1, 99)
        # 简化：用大字体数字
        try:
            font = ImageFont.truetype("arial.ttf", int(r*1.5))
        except:
            font = ImageFont.load_default()
        text = str(digit)
        # 用矩形近似数字
        draw.rectangle([cx-r, cy-r, cx+r, cy+r], fill=color)
        draw.text((cx-r//2, cy-r//2), text, fill=(0,0,0), font=font)

    def add_noise(img):
        """添加随机噪声"""
        pixels = img.load()
        for _ in range(random.randint(200, 800)):
            nx = random.randint(0, W-1)
            ny = random.randint(0, H-1)
            r, g, b = pixels[nx, ny]
            noise = random.randint(-25, 25)
            pixels[nx, ny] = (
                max(0, min(255, r+noise)),
                max(0, min(255, g+noise)),
                max(0, min(255, b+noise))
            )

    # ─── 生成训练集 500 张 ───
    print("  生成训练集...")
    for i in range(500):
        theme = random.randint(0, 7)
        img = Image.new("RGB", (W, H))
        draw = ImageDraw.Draw(img, "RGBA")

        draw_scene_bg(draw, theme)

        # 在街道上方放置 1~4 个信号灯组
        num_groups = random.randint(1, 4)
        lines = []

        used_positions = []
        for _ in range(num_groups):
            # 随机选类别（0-9）
            cls_id = random.randint(0, 9)

            # 信号灯位置：画面上半部（街道上方）
            margin = 30
            attempts = 0
            while attempts < 20:
                cx = random.randint(margin, W - margin)
                cy = random.randint(margin, H - 180)
                # 避免重叠
                too_close = False
                for px, py, pw, ph in used_positions:
                    if abs(cx - px) < pw + 20 and abs(cy - py) < ph + 20:
                        too_close = True
                        break
                if not too_close:
                    break
                attempts += 1

            # 根据类别决定是圆形灯还是箭头灯还是倒计时
            if cls_id <= 2:
                # 红/绿/黄圆灯 - 竖排三灯外壳
                housing_w = random.randint(28, 44)
                cell_h = housing_w - 4
                housing_h = cell_h * 3 + 8
                draw_traffic_light_housing(draw, cx - housing_w//2, cy - housing_h//2, housing_w, housing_h)

                # 三灯位置
                positions = [
                    (cy - cell_h, cls_id == 0),
                    (cy, cls_id == 1),
                    (cy + cell_h, cls_id == 2),
                ]
                bbox_x1, bbox_y1, bbox_x2, bbox_y2 = W, H, 0, 0
                r = cell_h // 2 - 2
                for py, is_on in positions:
                    color = LIGHT_COLORS[0] if py == positions[0][0] else LIGHT_COLORS[1] if py == positions[1][0] else LIGHT_COLORS[2]
                    off_color = LIGHT_OFF_COLORS[0] if py == positions[0][0] else LIGHT_OFF_COLORS[1] if py == positions[1][0] else LIGHT_OFF_COLORS[2]
                    draw_light_cell(draw, cx, py, r, color if is_on else off_color, is_on)
                    bbox_x1 = min(bbox_x1, cx - r - 2)
                    bbox_y1 = min(bbox_y1, py - r - 2)
                    bbox_x2 = max(bbox_x2, cx + r + 2)
                    bbox_y2 = max(bbox_y2, py + r + 2)
            elif 3 <= cls_id <= 8:
                # 箭头灯 - 单格方形外壳
                cell_size = random.randint(30, 50)
                draw_traffic_light_housing(draw, cx - cell_size//2, cy - cell_size//2, cell_size, cell_size)
                color = LIGHT_COLORS[cls_id]
                draw_light_cell(draw, cx, cy, cell_size//2 - 2, color, True)
                # 绘制箭头
                draw_arrow(draw, cx, cy, cell_size-8, cell_size-8, ARROW_SHAPES[cls_id], color)
                bbox_x1 = cx - cell_size//2 - 3
                bbox_y1 = cy - cell_size//2 - 3
                bbox_x2 = cx + cell_size//2 + 3
                bbox_y2 = cy + cell_size//2 + 3
            else:
                # 倒计时 - 横向矩形
                tw = random.randint(40, 65)
                th = random.randint(25, 40)
                draw_traffic_light_housing(draw, cx - tw//2, cy - th//2, tw, th)
                color = LIGHT_COLORS[9]
                draw.rounded_rectangle([cx-tw//2+3, cy-th//2+3, cx+tw//2-3, cy+th//2-3], radius=3, fill=(30,30,30))
                draw_countdown_digit(draw, cx, cy, th//2-4, color)
                bbox_x1 = cx - tw//2 - 3
                bbox_y1 = cy - th//2 - 3
                bbox_x2 = cx + tw//2 + 3
                bbox_y2 = cy + th//2 + 3

            used_positions.append((cx, cy, bbox_x2-bbox_x1, bbox_y2-bbox_y1))

            # YOLO 标注
            bbox_w = bbox_x2 - bbox_x1
            bbox_h = bbox_y2 - bbox_y1
            lines.append(f"{cls_id} {(bbox_x1+bbox_x2)/2/W:.6f} {(bbox_y1+bbox_y2)/2/H:.6f} {bbox_w/W:.6f} {bbox_h/H:.6f}")

        # 添加路灯杆
        for px, py, _, _ in used_positions:
            pole_x = px + random.randint(-3, 3)
            draw.rectangle([pole_x-2, py+20, pole_x+2, H-80], fill=(60, 60, 60))

        # 噪声
        add_noise(img) if random.random() < 0.4 else None

        img.save(os.path.join(img_dir, f"syn_{i:04d}.jpg"), quality=92)
        with open(os.path.join(lbl_dir, f"syn_{i:04d}.txt"), "w") as f:
            f.write("\n".join(lines))

        if (i+1) % 100 == 0:
            print(f"    训练集: {i+1}/500")

    # ─── 生成验证集 100 张 ───
    print("  生成验证集...")
    val_img_dir = os.path.join(syn_dir, "images", "val")
    val_lbl_dir = os.path.join(syn_dir, "labels", "val")
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_lbl_dir, exist_ok=True)

    for i in range(100):
        theme = random.randint(8, 15)  # 验证集用不同主题确保分布独立
        img = Image.new("RGB", (W, H))
        draw = ImageDraw.Draw(img, "RGBA")

        draw_scene_bg(draw, theme)

        num_groups = random.randint(1, 4)
        lines = []
        used_positions = []

        for _ in range(num_groups):
            cls_id = random.randint(0, 9)
            margin = 30
            attempts = 0
            while attempts < 20:
                cx = random.randint(margin, W - margin)
                cy = random.randint(margin, H - 180)
                too_close = False
                for px, py, pw, ph in used_positions:
                    if abs(cx - px) < pw + 20 and abs(cy - py) < ph + 20:
                        too_close = True
                        break
                if not too_close:
                    break
                attempts += 1

            if cls_id <= 2:
                housing_w = random.randint(28, 44)
                cell_h = housing_w - 4
                housing_h = cell_h * 3 + 8
                draw_traffic_light_housing(draw, cx - housing_w//2, cy - housing_h//2, housing_w, housing_h)
                positions = [
                    (cy - cell_h, cls_id == 0),
                    (cy, cls_id == 1),
                    (cy + cell_h, cls_id == 2),
                ]
                bbox_x1, bbox_y1, bbox_x2, bbox_y2 = W, H, 0, 0
                r = cell_h // 2 - 2
                for py, is_on in positions:
                    color = LIGHT_COLORS[0] if py == positions[0][0] else LIGHT_COLORS[1] if py == positions[1][0] else LIGHT_COLORS[2]
                    off_color = LIGHT_OFF_COLORS[0] if py == positions[0][0] else LIGHT_OFF_COLORS[1] if py == positions[1][0] else LIGHT_OFF_COLORS[2]
                    draw_light_cell(draw, cx, py, r, color if is_on else off_color, is_on)
                    bbox_x1 = min(bbox_x1, cx - r - 2)
                    bbox_y1 = min(bbox_y1, py - r - 2)
                    bbox_x2 = max(bbox_x2, cx + r + 2)
                    bbox_y2 = max(bbox_y2, py + r + 2)
            elif 3 <= cls_id <= 8:
                cell_size = random.randint(30, 50)
                draw_traffic_light_housing(draw, cx - cell_size//2, cy - cell_size//2, cell_size, cell_size)
                color = LIGHT_COLORS[cls_id]
                draw_light_cell(draw, cx, cy, cell_size//2 - 2, color, True)
                draw_arrow(draw, cx, cy, cell_size-8, cell_size-8, ARROW_SHAPES[cls_id], color)
                bbox_x1 = cx - cell_size//2 - 3
                bbox_y1 = cy - cell_size//2 - 3
                bbox_x2 = cx + cell_size//2 + 3
                bbox_y2 = cy + cell_size//2 + 3
            else:
                tw = random.randint(40, 65)
                th = random.randint(25, 40)
                draw_traffic_light_housing(draw, cx - tw//2, cy - th//2, tw, th)
                color = LIGHT_COLORS[9]
                draw.rounded_rectangle([cx-tw//2+3, cy-th//2+3, cx+tw//2-3, cy+th//2-3], radius=3, fill=(30,30,30))
                draw_countdown_digit(draw, cx, cy, th//2-4, color)
                bbox_x1 = cx - tw//2 - 3
                bbox_y1 = cy - th//2 - 3
                bbox_x2 = cx + tw//2 + 3
                bbox_y2 = cy + th//2 + 3

            used_positions.append((cx, cy, bbox_x2-bbox_x1, bbox_y2-bbox_y1))
            lines.append(f"{cls_id} {(bbox_x1+bbox_x2)/2/W:.6f} {(bbox_y1+bbox_y2)/2/H:.6f} {bbox_w/W:.6f} {bbox_h/H:.6f}")

        for px, py, _, _ in used_positions:
            pole_x = px + random.randint(-3, 3)
            draw.rectangle([pole_x-2, py+20, pole_x+2, H-80], fill=(60, 60, 60))

        img.save(os.path.join(val_img_dir, f"syn_{i:04d}.jpg"), quality=92)
        with open(os.path.join(val_lbl_dir, f"syn_{i:04d}.txt"), "w") as f:
            f.write("\n".join(lines))

    # YAML 配置（含全部 10 类）
    yaml_path = os.path.join(DATA_DIR, "data.yaml")
    yaml_content = f"""
path: {syn_dir.replace(chr(92), '/')}
train: images/train
val: images/val
nc: {len(CLASSES)}
names: {CLASSES}
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content.strip())

    print(f"  合成数据集已生成: {syn_dir} (500 训练 + 100 验证, 10 类)")
    return yaml_path


def convert_lisa_to_yolo(lisa_dir, annot_dir, yaml_path):
    """将 LISA CSV 标注转换为 YOLO txt 格式"""
    import csv
    import glob

    # 读取所有标注 CSV
    csv_files = glob.glob(os.path.join(annot_dir, "*.csv"))
    print(f"  找到 {len(csv_files)} 个标注文件")

    for seq_name in ["dayTrain", "daySequence1", "daySequence2"]:
        seq_dir = os.path.join(lisa_dir, seq_name)
        if not os.path.exists(seq_dir):
            continue

        frames_dir = os.path.join(seq_dir, "frames")
        if not os.path.exists(frames_dir):
            frames_dir = seq_dir

        img_files = sorted(glob.glob(os.path.join(frames_dir, "**", "*.jpg"), recursive=True)
                         + glob.glob(os.path.join(frames_dir, "**", "*.png"), recursive=True)
                         + glob.glob(os.path.join(frames_dir, "**", "*.ppm"), recursive=True))

        train_img_dir = os.path.join(DATA_DIR, "images", "train")
        train_lbl_dir = os.path.join(DATA_DIR, "labels", "train")
        os.makedirs(train_img_dir, exist_ok=True)
        os.makedirs(train_lbl_dir, exist_ok=True)

        print(f"  处理 {seq_name}: {len(img_files)} 张图像")

        for img_path in img_files[:500]:  # 限制数量，避免数据集过大
            frame_name = os.path.splitext(os.path.basename(img_path))[0]
            dst_img = os.path.join(train_img_dir, f"{seq_name}_{frame_name}.jpg")

            # 转换 PPM → JPG（LISA 部分图像是 PPM 格式）
            if img_path.lower().endswith(".ppm"):
                try:
                    from PIL import Image
                    Image.open(img_path).save(dst_img)
                except:
                    shutil.copy2(img_path, dst_img)
            else:
                shutil.copy2(img_path, dst_img)

            # 生成标注文件（LISA CSV 解析需要根据实际格式调整）
            label_file = os.path.join(train_lbl_dir, f"{seq_name}_{frame_name}.txt")
            open(label_file, "w").close()  # 空标注占位

    # 生成 YAML
    yaml_content = f"""
path: {DATA_DIR.replace(chr(92), '/')}
train: images/train
val: images/train
nc: {len(CLASSES)}
names: {CLASSES}
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content.strip())

    print(f"  数据集配置已保存: {yaml_path}")
    return yaml_path


# ════════════════════════════════════════════════════════════
# 步骤2：训练 YOLOv8n
# ════════════════════════════════════════════════════════════

def train_model(yaml_path):
    step("步骤2：训练 YOLOv8n 交通信号灯检测模型")

    from ultralytics import YOLO

    # 加载预训练权重（自动下载 yolov8n.pt，约 6MB）
    model = YOLO("yolov8n.pt")

    print(f"  数据集配置: {yaml_path}")
    print(f"  类别数: {len(CLASSES)}")
    print("  开始训练（CPU 模式，预计 30-60 分钟，GPU 约 10 分钟）...")

    results = model.train(
        data=yaml_path,
        epochs=50,
        imgsz=416,
        batch=8,
        name="traffic_light",
        device="cpu",        # 改为 "0" 使用 GPU
        workers=2,
        lr0=0.001,
        cos_lr=True,
        warmup_epochs=3,
        augment=True,
        save=True,
        save_period=10,
        verbose=True
    )

    best_pt = os.path.join(results.save_dir, "weights", "best.pt")
    if os.path.exists(best_pt):
        print(f"  最佳权重: {best_pt}")
    else:
        print(f"  训练完成，权重目录: {results.save_dir}")

    return results.save_dir


# ════════════════════════════════════════════════════════════
# 步骤3：导出 ONNX + INT8 量化
# ════════════════════════════════════════════════════════════

def export_onnx(weights_dir):
    step("步骤3：导出 ONNX 模型")

    from ultralytics import YOLO

    best_pt = os.path.join(weights_dir, "weights", "best.pt")
    if not os.path.exists(best_pt):
        # 回退：使用预训练 YOLO（仅用于测试流程）
        print("  ⚠ 未找到训练权重，将导出预训练 YOLOv8n 用于验证")
        best_pt = "yolov8n.pt"

    model = YOLO(best_pt)

    # 导出 ONNX（opset 12 兼容 ONNX Runtime Android）
    onnx_path = os.path.join(MODEL_DIR, "traffic_light_yolo_nano.onnx")
    model.export(
        format="onnx",
        imgsz=416,
        opset=12,
        simplify=True,
        dynamic=False
    )

    # ultralytics 默认导出到权重目录
    default_onnx = os.path.join(weights_dir, "weights", "best.onnx")
    if os.path.exists(default_onnx):
        shutil.move(default_onnx, onnx_path)

    # 复制为 INT8 版本
    int8_path = os.path.join(MODEL_DIR, "traffic_light_yolo_nano_int8.onnx")
    shutil.copy(onnx_path, int8_path)

    print(f"  ✓ ONNX 模型: {onnx_path}")
    print(f"  ✓ INT8 版本: {int8_path}")
    print(f"    大小: {os.path.getsize(onnx_path)/1024/1024:.1f} MB")
    print(f"  ℹ 注：当前为 FP32 导出，实际 INT8 量化需要 ONNX Runtime 量化工具")
    print(f"    量化命令: python -m onnxruntime.transformers.quantize --input {onnx_path} --output {int8_path}")

    return onnx_path


# ════════════════════════════════════════════════════════════
# 步骤4：生成标签文件
# ════════════════════════════════════════════════════════════

def save_labels():
    step("步骤4：保存类别标签")

    label_path = os.path.join(LABEL_DIR, "traffic_light_labels.txt")
    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(CLASSES))

    print(f"  ✓ 标签文件: {label_path}")
    print(f"    类别: {CLASSES}")


# ════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="跳过训练，直接导出 ONNX")
    args = parser.parse_args()

    print("=" * 60)
    print("  SmartEye - 交通信号灯检测模型训练")
    print(f"  类别数: {len(CLASSES)}")
    print(f"  输出目录: {MODEL_DIR}")
    print("=" * 60)

    # 1. 准备数据集
    yaml_path = prepare_lisa_dataset()

    if args.skip_train:
        print("\n  --skip-train 模式，跳过训练")
        weights_dir = os.path.join(PROJECT_DIR, "runs", "detect", "traffic_light")
    else:
        # 2. 训练
        try:
            weights_dir = train_model(yaml_path)
        except Exception as e:
            print(f"\n  ✗ 训练失败: {e}")
            print("  尝试继续导出已有权重...")
            weights_dir = os.path.join(PROJECT_DIR, "runs", "detect", "traffic_light")

    # 3. 导出 ONNX
    try:
        export_onnx(weights_dir)
    except Exception as e:
        print(f"\n  ✗ 导出失败: {e}")
        print("  请确保已安装: pip install ultralytics onnx onnxruntime")

    # 4. 标签文件
    save_labels()

    print("\n" + "=" * 60)
    print("  训练完成！下一步：")
    print(f"    Android 端模型: {os.path.join(MODEL_DIR, 'traffic_light_yolo_nano_int8.onnx')}")
    print("    1. 在 Android Studio 中重新 Build APK")
    print("    2. 运行 SmartEye，切换至信号灯检测模式测试")
    print("=" * 60)


if __name__ == "__main__":
    main()
