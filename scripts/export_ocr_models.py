"""
SmartEye OCR 模型准备脚本（API版）
=====================================
直接下载 PaddleOCR 官方 PP-OCRv4 推理模型，用 paddle2onnx Python API 转 ONNX。

用法：
    D:\ican\SmartEye\venv\Scripts\python.exe export_ocr_models.py
"""

import os
import sys
import tarfile
import urllib.request
import shutil
import paddle2onnx

PROJECT_DIR = r"D:\ican\SmartEye"
MODEL_DIR = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "models")
OCR_DIR   = os.path.join(PROJECT_DIR, "app", "src", "main", "assets", "ocr")
TEMP_DIR  = os.path.join(PROJECT_DIR, "temp_ocr")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OCR_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

# ---- 模型下载地址 ----
MODELS = {
    "det": {
        "name": "文字检测",
        "url": "https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_det_infer.tar",
        "tar": "ch_PP-OCRv4_det_infer.tar",
        "dir": "ch_PP-OCRv4_det_infer",
        "onnx": "ch_PP-OCRv4_det.onnx",
        "onnx_int8": "ch_PP-OCRv4_det_int8.onnx",
    },
    "cls": {
        "name": "方向分类",
        "url": "https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar",
        "tar": "ch_ppocr_mobile_v2.0_cls_infer.tar",
        "dir": "ch_ppocr_mobile_v2.0_cls_infer",
        "onnx": "ch_ppocr_mobile_v2.0_cls.onnx",
        "onnx_int8": "ch_ppocr_mobile_v2.0_cls_int8.onnx",
    },
    "rec": {
        "name": "文字识别",
        "url": "https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_infer.tar",
        "tar": "ch_PP-OCRv4_rec_infer.tar",
        "dir": "ch_PP-OCRv4_rec_infer",
        "onnx": "ch_PP-OCRv4_rec.onnx",
        "onnx_int8": "ch_PP-OCRv4_rec_int8.onnx",
    },
}

# ---- OCR 字典（从 Gitee 镜像获取） ----
DICT_URLS = [
    "https://gitee.com/paddlepaddle/PaddleOCR/raw/release/2.7/ppocr/utils/ppocr_keys_v1.txt",
    "https://raw.githubusercontent.com/PaddlePaddle/PaddleOCR/release/2.7/ppocr/utils/ppocr_keys_v1.txt",
]


def download(url, dest):
    print(f"  下载中: {url}")
    try:
        urllib.request.urlretrieve(url, dest)
        size_mb = os.path.getsize(dest) / (1024 * 1024)
        print(f"  完成 ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"  失败: {e}")
        return False


def download_with_fallback(urls, dest):
    for url in urls:
        if download(url, dest):
            return True
    return False


def main():
    print("=" * 60)
    print("  SmartEye OCR 模型准备（API版）")
    print("=" * 60)

    for key, cfg in MODELS.items():
        print(f"\n--- [{cfg['name']}] ---")

        tar_path = os.path.join(TEMP_DIR, cfg["tar"])
        extract_dir = os.path.join(TEMP_DIR, cfg["dir"])

        # 下载 tar 包
        if not os.path.exists(tar_path):
            if not download(cfg["url"], tar_path):
                continue
        else:
            print(f"  已缓存 tar 包")

        # 解压
        if not os.path.exists(extract_dir):
            print(f"  解压中...")
            with tarfile.open(tar_path, "r") as tar:
                tar.extractall(TEMP_DIR, filter="data")

        # 用 paddle2onnx API 转换
        onnx_path = os.path.join(MODEL_DIR, cfg["onnx"])
        if os.path.exists(onnx_path) and os.path.getsize(onnx_path) > 1024:
            print(f"  ONNX 已存在，跳过")
        else:
            print(f"  转换为 ONNX...")
            try:
                paddle2onnx.export(
                    model_filename=os.path.join(extract_dir, "inference.pdmodel"),
                    params_filename=os.path.join(extract_dir, "inference.pdiparams"),
                    save_file=onnx_path,
                    opset_version=12,
                )
                size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
                print(f"  完成 ({size_mb:.1f} MB)")
            except Exception as e:
                print(f"  转换失败: {e}")
                continue

        # 复制为 INT8 版本（当前为 FP32，后续可量化替换）
        int8_path = os.path.join(MODEL_DIR, cfg["onnx_int8"])
        if not os.path.exists(int8_path) or os.path.getsize(int8_path) < 1024:
            shutil.copy(onnx_path, int8_path)
            print(f"  INT8 副本已保存")

    # ---- 下载 OCR 字典 ----
    print(f"\n--- [OCR 字典] ---")
    dict_path = os.path.join(OCR_DIR, "ppocr_keys_v1.txt")
    if os.path.exists(dict_path) and os.path.getsize(dict_path) > 100:
        print(f"  字典已存在，跳过")
    else:
        download_with_fallback(DICT_URLS, dict_path)

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    print("  模型文件清单：")
    print("=" * 60)
    for root, dirs, files in os.walk(os.path.join(PROJECT_DIR, "app", "src", "main", "assets")):
        for f in files:
            path = os.path.join(root, f)
            size_kb = os.path.getsize(path) / 1024
            rel = path.replace(PROJECT_DIR + "\\", "")
            print(f"  {size_kb:>8.1f} KB  {rel}")

    # 清理临时文件
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print("\n  临时文件已清理。")


if __name__ == "__main__":
    main()
