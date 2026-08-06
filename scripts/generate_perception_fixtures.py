"""Generate deterministic variants for perception integration regression tests."""

from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageEnhance, ImageFont


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden"
SOURCE = GOLDEN / "source"
GENERATED = GOLDEN / "generated"


def variants(source: Path, prefix: str) -> list[dict[str, str]]:
    image = Image.open(source).convert("RGB")
    output = GENERATED / prefix
    output.mkdir(parents=True, exist_ok=True)
    transforms = {
        "original": image,
        "bright": ImageEnhance.Brightness(image).enhance(1.15),
        "dim": ImageEnhance.Brightness(image).enhance(0.80),
        "contrast": ImageEnhance.Contrast(image).enhance(1.15),
        "scaled": image.resize((960, 640), Image.Resampling.LANCZOS),
    }
    cases = []
    for name, result in transforms.items():
        path = output / f"{name}.jpg"
        result.save(path, quality=92, optimize=True)
        cases.append({"path": path.relative_to(ROOT).as_posix()})
    return cases


def ocr_samples() -> list[dict[str, str]]:
    output = GENERATED / "ocr"
    output.mkdir(parents=True, exist_ok=True)
    font_path = Path(r"C:\Windows\Fonts\ARIALUNI.TTF")
    if not font_path.exists():
        raise FileNotFoundError(f"Chinese font missing: {font_path}")
    cases = []
    for index, text in enumerate(("出口", "小心", "人民币", "12345")):
        font = ImageFont.truetype(str(font_path), 82)
        probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        box = probe.textbbox((0, 0), text, font=font)
        width, height = box[2] - box[0] + 40, box[3] - box[1] + 28
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text((20 - box[0], 14 - box[1]), text, fill="black", font=font)
        path = output / f"text_{index}.png"
        image.save(path)
        cases.append({"path": path.relative_to(ROOT).as_posix(), "expected": text})
    return cases


def main() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    manifest = {
        "note": "Generated fixtures are integration guards, not real-world accuracy measurements.",
        "object": variants(SOURCE / "objects_indoor.png", "object"),
        "traffic": variants(SOURCE / "traffic_red.png", "traffic"),
        "ocr": ocr_samples(),
    }
    (GOLDEN / "perception_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated {sum(len(v) for k, v in manifest.items() if isinstance(v, list))} fixtures")


if __name__ == "__main__":
    main()
