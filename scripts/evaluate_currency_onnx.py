"""Evaluate an exported currency ONNX model on the fixed independent test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    value = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((value - MEAN) / STD)[None, ...]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    labels = (ROOT / "app/src/main/assets/labels/currency_labels.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    test_paths = json.loads((ROOT / "temp_models/currency_split.json").read_text(
        encoding="utf-8"
    ))["test"]
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    matrix = [[0 for _ in labels] for _ in labels]
    for relative in test_paths:
        expected_name = Path(relative).parts[0]
        expected = labels.index(expected_name)
        logits = session.run(None, {input_name: preprocess(ROOT / "currency_data" / relative)})[0][0]
        actual = int(logits.argmax())
        matrix[expected][actual] += 1
    total = sum(map(sum, matrix))
    correct = sum(matrix[i][i] for i in range(len(labels)))
    accuracy = correct / total
    print(f"accuracy={accuracy:.4f} ({correct}/{total})")
    print("labels=", labels)
    print("confusion_matrix=", matrix)
    return 0 if accuracy >= 0.98 else 1


if __name__ == "__main__":
    raise SystemExit(main())
