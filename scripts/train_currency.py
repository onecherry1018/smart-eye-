"""Train and export the SmartEye RMB classifier.

The class order is derived from torchvision ImageFolder and exported alongside
the model so Android always decodes logits with the same mapping.
"""

import argparse
import json
import os
from pathlib import Path
import random


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_DIR / "currency_data"
MODEL_DIR = PROJECT_DIR / "app" / "src" / "main" / "assets" / "models"
LABEL_DIR = PROJECT_DIR / "app" / "src" / "main" / "assets" / "labels"
CHECKPOINT_DIR = PROJECT_DIR / "temp_models"
CHECKPOINT_PATH = CHECKPOINT_DIR / "currency_mobilenet_v3_small.pt"
FP32_MODEL_PATH = MODEL_DIR / "currency_mobilenet_v4.onnx"
LABEL_PATH = LABEL_DIR / "currency_labels.txt"
SPLIT_PATH = CHECKPOINT_DIR / "currency_split.json"
REPORT_PATH = CHECKPOINT_DIR / "currency_evaluation.json"

IMAGE_SIZE = 224
VALID_CLASSES = {"1元", "5元", "10元", "20元", "50元", "100元"}
NON_CURRENCY_CLASS = "非纸币"
SEED = 42


def seed_everything(torch_module) -> None:
    random.seed(SEED)
    torch_module.manual_seed(SEED)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(SEED)


def class_names_from_data(data_dir: Path) -> list[str]:
    names = sorted(entry.name for entry in os.scandir(data_dir) if entry.is_dir())
    if set(names) not in (VALID_CLASSES, VALID_CLASSES | {NON_CURRENCY_CLASS}):
        raise ValueError(f"Expected six RMB classes with optional 非纸币, found: {names}")
    return names


def export_labels(class_names: list[str]) -> None:
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    LABEL_PATH.write_text("\n".join(class_names) + "\n", encoding="utf-8", newline="\n")


def build_model(models, nn, num_classes: int, pretrained: bool):
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


def capture_group(path: str) -> str:
    """New captures use SESSION__... names; legacy images remain individual groups."""
    stem = Path(path).stem
    return stem.split("__", 1)[0] if "__" in stem else stem


def stratified_split(samples, class_names: list[str]):
    """Create a deterministic 70/15/15 split without leaking capture bursts."""
    by_class = {index: {} for index in range(len(class_names))}
    for index, (_, label) in enumerate(samples):
        group = capture_group(samples[index][0])
        by_class[label].setdefault(group, []).append(index)
    train_indices, validation_indices, test_indices = [], [], []
    rng = random.Random(SEED)
    for label, grouped in by_class.items():
        groups = list(grouped.values())
        if len(groups) < 3:
            raise ValueError(
                f"{class_names[label]} only has {len(groups)} capture batch(es); "
                "collect at least 3 sessions so train/validation/test do not share a burst"
            )
        rng.shuffle(groups)
        train_end = min(max(1, int(len(groups) * 0.70)), len(groups) - 2)
        validation_end = min(max(train_end + 1, train_end + int(len(groups) * 0.15)), len(groups) - 1)
        train_indices.extend(i for group in groups[:train_end] for i in group)
        validation_indices.extend(i for group in groups[train_end:validation_end] for i in group)
        test_indices.extend(i for group in groups[validation_end:] for i in group)
    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    rng.shuffle(test_indices)
    return train_indices, validation_indices, test_indices


def evaluate(model, loader, device, class_names: list[str]):
    import torch

    matrix = [[0 for _ in class_names] for _ in class_names]
    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for expected, actual in zip(labels.tolist(), predictions.tolist()):
                matrix[expected][actual] += 1
    per_class = {}
    for index, name in enumerate(class_names):
        true_positive = matrix[index][index]
        false_positive = sum(row[index] for row in matrix) - true_positive
        false_negative = sum(matrix[index]) - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1}
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(class_names)))
    return {"accuracy": correct / max(total, 1), "class_names": class_names,
            "confusion_matrix": matrix, "per_class": per_class, "test_samples": total}


def train(data_dir: Path, epochs: int, batch_size: int, learning_rate: float) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, models, transforms

    seed_everything(torch)
    class_names = class_names_from_data(data_dir)
    export_labels(class_names)

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    validation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    base = datasets.ImageFolder(data_dir)
    if base.classes != class_names:
        raise RuntimeError("ImageFolder class order differs from exported labels")
    train_indices, validation_indices, test_indices = stratified_split(base.samples, class_names)
    split_document = {
        "seed": SEED,
        "train": [str(Path(base.samples[i][0]).relative_to(data_dir)) for i in train_indices],
        "validation": [str(Path(base.samples[i][0]).relative_to(data_dir)) for i in validation_indices],
        "test": [str(Path(base.samples[i][0]).relative_to(data_dir)) for i in test_indices],
    }
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split_document, ensure_ascii=False, indent=2), encoding="utf-8")

    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, indices, transform):
            self.indices = list(indices)
            self.dataset = datasets.ImageFolder(data_dir, transform=transform)

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, index):
            return self.dataset[self.indices[index]]

    train_loader = DataLoader(
        IndexedDataset(train_indices, train_transform), batch_size=batch_size,
        shuffle=True, num_workers=0,
    )
    validation_loader = DataLoader(
        IndexedDataset(validation_indices, validation_transform), batch_size=batch_size,
        shuffle=False, num_workers=0,
    )
    test_loader = DataLoader(
        IndexedDataset(test_indices, validation_transform), batch_size=batch_size,
        shuffle=False, num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(models, nn, len(class_names), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    print(f"Split sizes: train={len(train_indices)}, validation={len(validation_indices)}, test={len(test_indices)}")

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in validation_loader:
                predictions = model(images.to(device)).argmax(dim=1).cpu()
                correct += predictions.eq(labels).sum().item()
                total += labels.numel()
        accuracy = correct / max(total, 1)
        print(f"Epoch {epoch + 1:02d}/{epochs}: validation accuracy={accuracy:.4f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save({"state_dict": model.state_dict(), "class_names": class_names}, CHECKPOINT_PATH)

    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    best_checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["state_dict"])
    report = evaluate(model, test_loader, device, class_names)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Independent test accuracy: {report['accuracy']:.4f} ({report['test_samples']} samples)")
    for name, metrics in report["per_class"].items():
        print(f"  {name}: P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    print(f"Evaluation report: {REPORT_PATH}")


def export_onnx(data_dir: Path) -> None:
    import onnx
    import torch
    import torch.nn as nn
    from torchvision import models

    class_names = class_names_from_data(data_dir)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if checkpoint["class_names"] != class_names:
        raise RuntimeError("Checkpoint classes do not match the current dataset")

    model = build_model(models, nn, len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    export_labels(class_names)

    torch.onnx.export(
        model,
        torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE),
        FP32_MODEL_PATH,
        export_params=True,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        external_data=False,
        dynamo=False,
    )
    exported = onnx.load(FP32_MODEL_PATH)
    onnx.checker.check_model(exported)
    onnx.save_model(exported, FP32_MODEL_PATH, save_as_external_data=False)
    metadata = {"class_names": class_names, "input_shape": [1, 3, IMAGE_SIZE, IMAGE_SIZE]}
    FP32_MODEL_PATH.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Single-file ONNX model: {FP32_MODEL_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--mode", choices=("train", "export", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    if args.mode in ("train", "all"):
        train(args.data, args.epochs, args.batch_size, args.learning_rate)
    if args.mode in ("export", "all"):
        export_onnx(args.data)


if __name__ == "__main__":
    main()
