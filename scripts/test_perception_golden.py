"""Golden integration checks for object, traffic-light, and OCR recognition models."""

import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app/src/main/assets"
MANIFEST = ROOT / "tests/golden/perception_manifest.json"


def letterbox(path: Path, size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    scale = min(size / image.width, size / image.height)
    resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None]


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def object_predictions(model: ort.InferenceSession, path: Path) -> dict[str, float]:
    labels = [line.split(":", 1)[-1].strip() for line in (ASSETS / "labels/coco_labels.txt").read_text(encoding="utf-8").splitlines()]
    output = model.run(None, {model.get_inputs()[0].name: letterbox(path, 640)})[0][0]
    scores = output[4:, :]
    return {label: float(scores[i].max()) for i, label in enumerate(labels[: scores.shape[0]])}


def traffic_predictions(model: ort.InferenceSession, path: Path) -> dict[str, float]:
    labels = [line.split(":", 1)[-1].strip() for line in (ASSETS / "labels/traffic_light_labels.txt").read_text(encoding="utf-8").splitlines()]
    output = model.run(None, {model.get_inputs()[0].name: letterbox(path, 416)})[0][0]
    scores = output[4:, :]
    return {label: float(scores[i].max()) for i, label in enumerate(labels[: scores.shape[0]])}


def ocr_prediction(model: ort.InferenceSession, path: Path) -> str:
    image = Image.open(path).convert("RGB")
    width = max(8, min(320, round(image.width * 48 / image.height)))
    image = image.resize((width, 48), Image.Resampling.BILINEAR)
    # Android/Paddle preprocessing uses BGR order and [-1, 1] normalization.
    array = np.asarray(image, dtype=np.float32)[..., ::-1].transpose(2, 0, 1) / 127.5 - 1.0
    output = model.run(None, {model.get_inputs()[0].name: array[None]})[0][0]
    chars = [line.rstrip("\r\n") for line in (ASSETS / "ocr/ppocr_keys_v1.txt").read_text(encoding="utf-8").splitlines()]
    result, previous = [], -1
    for index in output.argmax(axis=1):
        index = int(index)
        if index != 0 and index != previous and index - 1 < len(chars):
            result.append(chars[index - 1])
        previous = index
    return "".join(result)


def main() -> int:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    object_model = session(ASSETS / "models/object_yolov8n.onnx")
    traffic_model = session(ASSETS / "models/traffic_light_yolo_nano.onnx")
    ocr_model = session(ASSETS / "models/ch_PP-OCRv4_rec.onnx")
    failures = []

    required_objects = {"person", "chair", "dining table", "cup", "bottle", "backpack"}
    for case in data["object"]:
        scores = object_predictions(object_model, ROOT / case["path"])
        found = {name for name in required_objects if scores.get(name, 0) >= 0.25}
        print(f"object {case['path']}: {sorted(found)}")
        if not {"person", "chair", "dining table"}.issubset(found):
            failures.append(f"{case['path']}: missing core objects; scores={{{', '.join(f'{k}:{scores[k]:.3f}' for k in sorted(required_objects))}}}")

    for case in data["traffic"]:
        scores = traffic_predictions(traffic_model, ROOT / case["path"])
        print(f"traffic {case['path']}: {scores}")
        if scores.get("red", 0) < 0.40:
            failures.append(f"{case['path']}: red score {scores.get('red', 0):.3f} < 0.40")

    for case in data["ocr"]:
        actual = ocr_prediction(ocr_model, ROOT / case["path"])
        print(f"ocr {case['path']}: expected={case['expected']!r}, actual={actual!r}")
        if actual != case["expected"]:
            failures.append(f"{case['path']}: expected {case['expected']!r}, got {actual!r}")

    if failures:
        print("Golden regression failed:\n" + "\n".join(failures))
        return 1
    print(f"Golden regression passed: {len(data['object']) + len(data['traffic']) + len(data['ocr'])} fixtures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
