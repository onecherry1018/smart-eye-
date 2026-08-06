"""
SmartEye 模型导出脚本
=====================
自动下载预训练模型并导出 ONNX 格式。
所有文件输出到 D:\ican\SmartEye\app\src\main\assets\

用法：
    python export_models.py

依赖（先装好）：
    pip install torch ultralytics onnx paddlepaddle paddleocr paddle2onnx
"""

import os
import sys
import shutil
import urllib.request

# ---- 配置 ----
PROJECT_DIR = r"D:\ican\SmartEye"
MODEL_DIR = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "models")
LABEL_DIR = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "labels")
OCR_DIR   = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "ocr")
TEMP_DIR  = os.path.join(PROJECT_DIR, "temp_models")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LABEL_DIR, exist_ok=True)
os.makedirs(OCR_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)


def step(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


# ============================================================
# P0-1: YOLOv8n 物体检测模型 → ONNX
# 使用 ultralytics 官方预训练权重，可直接检测 80 类 COCO 物体
# ============================================================
def export_yolo():
    step("P0-1: 导出 YOLOv8n 物体检测模型")
    print("  正在下载官方预训练权重...")

    from ultralytics import YOLO

    # 自动下载 yolov8n.pt（约 6MB），导出 ONNX
    model = YOLO("yolov8n.pt")

    print("  正在导出 ONNX (输入尺寸 416x416)...")
    model.export(
        format="onnx",
        imgsz=416,
        opset=12,
        simplify=True,
        dynamic=False
    )

    # ultralytics 默认导出到当前目录，文件名为 yolov8n.onnx
    src = os.path.join(os.getcwd(), "yolov8n.onnx")
    dst = os.path.join(MODEL_DIR, "yolo_nano_v3.onnx")
    if os.path.exists(src):
        shutil.move(src, dst)
        print(f"  ✓ 物体检测模型已保存: {dst}")
    else:
        print("  ✗ 导出失败，请检查 ultralytics 安装")

    # 也复制一份作为中端模型（代码里会根据设备档位选择）
    shutil.copy(dst, os.path.join(MODEL_DIR, "yolo_nano_v3_int8.onnx"))
    print("  ✓ 已复制为 yolo_nano_v3_int8.onnx（注：实际未量化，后续可用 INT8 量化工具优化）")


# ============================================================
# P0-2: COCO 类别标签文件
# ============================================================
def create_coco_labels():
    step("P0-2: 生成 COCO 类别标签文件")

    coco_labels = [
        "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
        "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
        "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
        "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
        "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
        "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
        "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
        "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
        "remote","keyboard","cell phone","microwave","oven","toaster","sink",
        "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
    ]

    path = os.path.join(LABEL_DIR, "coco_labels.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(coco_labels))

    print(f"  ✓ 标签文件已保存: {path} ({len(coco_labels)} 类)")


# ============================================================
# P0-3: PaddleOCR 预训练模型 → ONNX（三件套）
# ============================================================
def export_ocr():
    step("P0-3: 导出 PaddleOCR PP-OCRv4 模型（检测 + 方向 + 识别）")

    import paddle
    from paddleocr import PaddleOCR

    # 先用 PaddleOCR 初始化一次，触发自动下载预训练模型
    print("  正在下载 PP-OCRv4 预训练模型（首次运行需下载约 50MB）...")
    ocr = PaddleOCR(lang="ch", use_angle_cls=True)

    # PaddleOCR 模型存放在用户目录下，找到它们
    # 默认路径：~/.paddleocr/whl/
    paddle_home = os.path.expanduser("~/.paddleocr")

    # 搜索下载的模型目录
    import glob
    det_dirs = glob.glob(os.path.join(paddle_home, "**", "*det*", "inference*"), recursive=True)
    cls_dirs = glob.glob(os.path.join(paddle_home, "**", "*cls*", "inference*"), recursive=True)
    rec_dirs = glob.glob(os.path.join(paddle_home, "**", "*rec*", "inference*"), recursive=True)

    # 去重（取第一个）
    det_dir = det_dirs[0] if det_dirs else None
    cls_dir = cls_dirs[0] if cls_dirs else None
    rec_dir = rec_dirs[0] if rec_dirs else None

    # ---- 文字检测模型 ----
    if det_dir:
        print(f"  文字检测模型目录: {det_dir}")
        cmd = (
            f'paddle2onnx --model_dir "{det_dir}" '
            f'--model_filename inference.pdmodel '
            f'--params_filename inference.pdiparams '
            f'--save_file "{os.path.join(MODEL_DIR, "ch_PP-OCRv4_det.onnx")}" '
            f'--opset_version 12'
        )
        os.system(cmd)
        # 复制为 INT8 版本名（实际未量化）
        shutil.copy(
            os.path.join(MODEL_DIR, "ch_PP-OCRv4_det.onnx"),
            os.path.join(MODEL_DIR, "ch_PP-OCRv4_det_int8.onnx")
        )
        print("  ✓ 文字检测模型已保存")
    else:
        print("  ✗ 未找到检测模型目录，请手动运行 PaddleOCR 后重试")

    # ---- 方向分类模型 ----
    if cls_dir:
        print(f"  方向分类模型目录: {cls_dir}")
        cmd = (
            f'paddle2onnx --model_dir "{cls_dir}" '
            f'--model_filename inference.pdmodel '
            f'--params_filename inference.pdiparams '
            f'--save_file "{os.path.join(MODEL_DIR, "ch_ppocr_mobile_v2.0_cls.onnx")}" '
            f'--opset_version 12'
        )
        os.system(cmd)
        shutil.copy(
            os.path.join(MODEL_DIR, "ch_ppocr_mobile_v2.0_cls.onnx"),
            os.path.join(MODEL_DIR, "ch_ppocr_mobile_v2.0_cls_int8.onnx")
        )
        print("  ✓ 方向分类模型已保存")
    else:
        print("  ✗ 未找到分类模型目录")

    # ---- 文字识别模型 ----
    if rec_dir:
        print(f"  文字识别模型目录: {rec_dir}")
        cmd = (
            f'paddle2onnx --model_dir "{rec_dir}" '
            f'--model_filename inference.pdmodel '
            f'--params_filename inference.pdiparams '
            f'--save_file "{os.path.join(MODEL_DIR, "ch_PP-OCRv4_rec.onnx")}" '
            f'--opset_version 12'
        )
        os.system(cmd)
        shutil.copy(
            os.path.join(MODEL_DIR, "ch_PP-OCRv4_rec.onnx"),
            os.path.join(MODEL_DIR, "ch_PP-OCRv4_rec_int8.onnx")
        )
        print("  ✓ 文字识别模型已保存")
    else:
        print("  ✗ 未找到识别模型目录")


# ============================================================
# P0-4: OCR 字典文件
# ============================================================
def download_ocr_dict():
    step("P0-4: 下载 OCR 字典文件")

    # PaddleOCR 字典通常随 pip 包一起安装，找出来
    import paddleocr
    pkg_dir = os.path.dirname(paddleocr.__file__)

    # 尝试多个可能的位置
    candidates = [
        os.path.join(pkg_dir, "ppocr", "utils", "ppocr_keys_v1.txt"),
        os.path.join(pkg_dir, "..", "ppocr", "utils", "ppocr_keys_v1.txt"),
        os.path.join(os.path.expanduser("~"), ".paddleocr", "ppocr_keys_v1.txt"),
    ]

    found = False
    for src in candidates:
        if os.path.exists(src):
            dst = os.path.join(OCR_DIR, "ppocr_keys_v1.txt")
            shutil.copy(src, dst)
            print(f"  ✓ OCR 字典已保存: {dst}")
            found = True
            break

    if not found:
        # 尝试 pip show 找到包位置
        print("  ⚠ 未找到字典文件，尝试从 GitHub 下载...")
        url = "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/main/ppocr/utils/ppocr_keys_v1.txt"
        try:
            urllib.request.urlretrieve(url, os.path.join(OCR_DIR, "ppocr_keys_v1.txt"))
            print("  ✓ OCR 字典下载完成")
        except:
            print("  ✗ 下载失败，请手动从 PaddleOCR GitHub 仓库获取 ppocr_keys_v1.txt")


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  SmartEye 模型准备脚本")
    print("  目标目录:", MODEL_DIR)
    print("=" * 60)

    try:
        export_yolo()
    except Exception as e:
        print(f"  ✗ YOLO 导出异常: {e}")

    create_coco_labels()

    try:
        export_ocr()
    except Exception as e:
        print(f"  ✗ OCR 导出异常: {e}")

    try:
        download_ocr_dict()
    except Exception as e:
        print(f"  ✗ 字典下载异常: {e}")

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    print("  导出完成！模型文件清单：")
    print("=" * 60)

    for root, dirs, files in os.walk(os.path.join(PROJECT_DIR, "app", "src", "main", "assets")):
        for f in files:
            path = os.path.join(root, f)
            size_kb = os.path.getsize(path) / 1024
            print(f"  {path.replace(PROJECT_DIR, '')}  ({size_kb:.1f} KB)")

    print("\n  下一步：")
    print("    1. 在 Android Studio 中打开 D:\\ican\\SmartEye")
    print("    2. 等待 Gradle Sync 完成")
    print("    3. 连接手机，运行 ./gradlew assembleDebug")
    print("    4. adb install 安装到手机测试")


if __name__ == "__main__":
    main()
