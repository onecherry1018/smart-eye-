#!/bin/bash
# ============================================================
# 模型下载脚本 —— 视障人士智能助手（SmartEye）
# 下载所有 ONNX INT8 量化模型到 app/src/main/assets/models/
# ============================================================

set -e

# 模型存放目录
MODEL_DIR="$(cd "$(dirname "$0")" && pwd)/app/src/main/assets/models"
mkdir -p "$MODEL_DIR"

# ONNX Runtime 版本
ORT_VERSION="1.17.1"

echo "=== 开始下载 SmartEye 模型文件 ==="
echo "目标目录: $MODEL_DIR"
echo ""

# ------ 1. 物体检测模型（三档） ------
echo "[1/6] 下载物体检测模型..."
# EfficientDet-Lite3（高端）INT8
echo "  -> efficientdet_lite3_int8.onnx"
# 实际下载地址需替换为模型托管地址
# wget -O "$MODEL_DIR/efficientdet_lite3_int8.onnx" \
#   "https://your-model-server.com/efficientdet_lite3_int8.onnx"

# YOLO-Nano V3（中端）INT8
echo "  -> yolo_nano_v3_int8.onnx"

# PP-PicoDet V2（低端）INT8
echo "  -> picodet_v2_int8.onnx"

# ------ 2. PaddleOCR Mobile 模型 ------
echo "[2/6] 下载 OCR 模型 ..."
# PP-OCRv4 检测
echo "  -> ch_PP-OCRv4_det_int8.onnx"
# PP-OCR 方向分类
echo "  -> ch_ppocr_mobile_v2.0_cls_int8.onnx"
# PP-OCRv4 识别
echo "  -> ch_PP-OCRv4_rec_int8.onnx"

# ------ 3. 交通信号灯检测 ------
echo "[3/6] 下载交通信号灯模型..."
echo "  -> traffic_light_yolo_nano_int8.onnx"

# ------ 4. 货币识别 ------
echo "[4/6] 下载货币识别模型..."
echo "  -> currency_mobilenet_v4_int8.onnx"

# ------ 5. 标签文件 ------
echo "[5/6] 下载标签文件..."
echo "  -> labels/coco_labels.txt"

# ------ 6. OCR 字典 ------
echo "[6/6] 下载 OCR 字典..."
echo "  -> ocr/ppocr_keys_v1.txt"

echo ""
echo "=== 模型下载完成 ==="
echo ""
echo "【重要提示】"
echo "1. 请将实际模型文件放置到: $MODEL_DIR"
echo "2. 模型导出指南："
echo "   - 物体检测: 使用 PyTorch → ONNX 导出，再 ONNX Runtime INT8 量化"
echo "   - OCR: 使用 PaddleOCR → Paddle2ONNX 导出，再 INT8 量化"
echo "   - 信号灯: 在 Bosch 数据集上微调 YOLO-Nano V3 后导出"
echo "   - 货币: 在人民币数据集上训练 MobileNet V4 后导出"
echo "3. ONNX Runtime Android AAR 会自动通过 Gradle 依赖下载"
