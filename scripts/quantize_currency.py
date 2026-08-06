"""Static INT8 quantization for the currency classifier."""

import json
from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
FP32_MODEL = ROOT / "app/src/main/assets/models/currency_mobilenet_v4.onnx"
INT8_MODEL = ROOT / "app/src/main/assets/models/currency_mobilenet_v4_int8.onnx"
PREPROCESSED_MODEL = ROOT / "temp_models/currency_mobilenet_v4_preprocessed.onnx"
SPLIT = ROOT / "temp_models/currency_split.json"
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((array - MEAN) / STD)[None, ...]


class CurrencyCalibrationReader(CalibrationDataReader):
    def __init__(self, paths: list[Path]):
        self.items = iter(paths)

    def get_next(self):
        try:
            return {"input": preprocess(next(self.items))}
        except StopIteration:
            return None


def main() -> None:
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    calibration_paths = [ROOT / "currency_data" / path for path in split["train"][:120]]
    PREPROCESSED_MODEL.parent.mkdir(parents=True, exist_ok=True)
    quant_pre_process(FP32_MODEL, PREPROCESSED_MODEL)
    quantize_static(
        PREPROCESSED_MODEL,
        INT8_MODEL,
        CurrencyCalibrationReader(calibration_paths),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        calibrate_method=CalibrationMethod.MinMax,
    )
    print(f"INT8 model: {INT8_MODEL} ({INT8_MODEL.stat().st_size / 1024 / 1024:.2f} MiB)")


if __name__ == "__main__":
    main()
