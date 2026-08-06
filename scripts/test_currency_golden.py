"""End-to-end regression test for currency image preprocessing and ONNX decoding.

These samples come from the training corpus, so this is an integration guard,
not an independent accuracy evaluation.
"""

import json
import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "app/src/main/assets/models/currency_mobilenet_v4.onnx"
LABELS = ROOT / "app/src/main/assets/labels/currency_labels.txt"
MANIFEST = ROOT / "tests/golden/currency_manifest.json"
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((array - MEAN) / STD)[None, ...]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max()
    values = np.exp(shifted)
    return values / values.sum()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    labels = [line.strip() for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = json.loads(MANIFEST.read_text(encoding="utf-8"))
    session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    failures = []
    for case in cases:
        scores = softmax(session.run(None, {input_name: preprocess(ROOT / case["path"])})[0][0])
        index = int(scores.argmax())
        actual = labels[index]
        confidence = float(scores[index])
        print(f"{case['path']}: {actual} ({confidence:.4f})")
        if actual != case["expected"]:
            failures.append(f"{case['path']}: expected {case['expected']}, got {actual}")
    if failures:
        print("Golden regression failed:\n" + "\n".join(failures))
        return 1
    print(f"Golden regression passed: {len(cases)}/{len(cases)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
