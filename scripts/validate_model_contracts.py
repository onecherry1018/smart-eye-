"""Validate the ONNX files required by the Android application."""

from pathlib import Path
import sys

import onnx


MODELS = {
    "currency_mobilenet_v4.onnx": ((1, 3, 224, 224), (1, 6)),
    "object_yolov8n.onnx": ((1, 3, 640, 640), (1, 84, 8400)),
    "traffic_light_yolo_nano.onnx": ((1, 3, 416, 416), (1, 7, 3549)),
}


def concrete_shape(value_info):
    return tuple(dim.dim_value for dim in value_info.type.tensor_type.shape.dim)


def validate(model_dir: Path) -> list[str]:
    errors = []
    for name, (expected_input, expected_output) in MODELS.items():
        path = model_dir / name
        if not path.exists():
            errors.append(f"{name}: file is missing")
            continue
        try:
            model = onnx.load(path, load_external_data=True)
            onnx.checker.check_model(model)
        except Exception as error:
            errors.append(f"{name}: invalid or incomplete model: {error}")
            continue
        actual_input = concrete_shape(model.graph.input[0])
        actual_output = concrete_shape(model.graph.output[0])
        if actual_input != expected_input:
            errors.append(f"{name}: input {actual_input}, expected {expected_input}")
        if actual_output != expected_output:
            errors.append(f"{name}: output {actual_output}, expected {expected_output}")
    return errors


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    failures = validate(root / "app" / "src" / "main" / "assets" / "models")
    if failures:
        print("Model contract validation failed:")
        print("\n".join(f"- {failure}" for failure in failures))
        sys.exit(1)
    print("Model contracts are valid.")
