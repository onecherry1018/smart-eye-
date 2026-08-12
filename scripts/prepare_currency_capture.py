"""Import phone capture batches and audit RMB training data quality."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

from PIL import Image, ImageStat


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "currency_data"
INBOX = ROOT / "currency_capture_inbox"
CLASSES = ("1元", "5元", "10元", "20元", "50元", "100元", "非纸币")
TARGET_COUNTS = {name: 200 for name in CLASSES}
TARGET_COUNTS["非纸币"] = 500
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def perceptual_hash(image: Image.Image) -> str:
    gray = image.convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    mean = sum(pixels) / len(pixels)
    bits = "".join("1" if value >= mean else "0" for value in pixels)
    return f"{int(bits, 2):064x}"


def quality(image: Image.Image) -> tuple[bool, str]:
    if min(image.size) < 480:
        return False, "分辨率过低"
    gray = image.convert("L").resize((256, 256))
    stats = ImageStat.Stat(gray)
    mean, contrast = stats.mean[0], stats.stddev[0]
    if mean < 25:
        return False, "画面过暗"
    if mean > 240:
        return False, "画面过亮"
    if contrast < 12:
        return False, "画面对比度过低或严重模糊"
    return True, "ok"


def init_inbox() -> None:
    for name in CLASSES:
        (INBOX / name).mkdir(parents=True, exist_ok=True)
    (INBOX / "README.txt").write_text(
        "把手机原始照片放入对应面额目录；非纸币目录放空桌面、书本、手、银行卡等。\n",
        encoding="utf-8",
    )
    print(f"Capture inbox ready: {INBOX}")


def import_batch(session: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", session):
        raise ValueError("session 只能包含英文字母、数字、下划线和短横线")
    init_inbox()
    imported = rejected = duplicates = 0
    seen_hashes = set()
    for path in DATA.rglob("*"):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(path) as image:
                    seen_hashes.add(perceptual_hash(image))
            except Exception:
                pass

    for class_name in CLASSES:
        destination = DATA / class_name
        destination.mkdir(parents=True, exist_ok=True)
        existing_indices = []
        for path in destination.glob(f"{session}__*.jpg"):
            try:
                existing_indices.append(int(path.stem.rsplit("__", 1)[1]))
            except (IndexError, ValueError):
                pass
        next_index = max(existing_indices, default=0) + 1
        for source in sorted((INBOX / class_name).glob("*")):
            if not source.is_file() or source.suffix.lower() not in EXTENSIONS:
                continue
            try:
                with Image.open(source) as checked:
                    checked.verify()
                with Image.open(source) as opened:
                    image = opened.convert("RGB")
                    accepted, reason = quality(image)
                    image_hash = perceptual_hash(image)
                    if not accepted:
                        print(f"REJECT {source.name}: {reason}")
                        rejected += 1
                        continue
                    if image_hash in seen_hashes:
                        print(f"DUPLICATE {source.name}")
                        duplicates += 1
                        continue
                    seen_hashes.add(image_hash)
                    target = destination / f"{session}__{next_index:04d}.jpg"
                    image.save(target, quality=94, optimize=True)
                    next_index += 1
                    imported += 1
            except Exception as error:
                print(f"REJECT {source.name}: {error}")
                rejected += 1
    print(f"Imported={imported}, duplicates={duplicates}, rejected={rejected}")


def audit() -> int:
    counts = Counter()
    dimensions = defaultdict(Counter)
    exact_hashes = defaultdict(list)
    failures = []
    for class_name in CLASSES:
        directory = DATA / class_name
        for path in directory.glob("*") if directory.exists() else ():
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            counts[class_name] += 1
            try:
                exact_hashes[hashlib.sha256(path.read_bytes()).hexdigest()].append(str(path.relative_to(ROOT)))
                with Image.open(path) as image:
                    dimensions[class_name][f"{image.width}x{image.height}"] += 1
                    accepted, reason = quality(image.convert("RGB"))
                    if not accepted:
                        failures.append({"path": str(path.relative_to(ROOT)), "reason": reason})
            except Exception as error:
                failures.append({"path": str(path.relative_to(ROOT)), "reason": str(error)})
    duplicates = [paths for paths in exact_hashes.values() if len(paths) > 1]
    shortages = {name: max(0, TARGET_COUNTS[name] - counts[name]) for name in CLASSES}
    report = {"counts": dict(counts), "target_counts": TARGET_COUNTS, "shortages": shortages,
              "quality_failures": failures, "exact_duplicate_groups": duplicates,
              "top_dimensions": {name: dimensions[name].most_common(5) for name in CLASSES}}
    report_path = ROOT / "temp_models/currency_data_audit.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in CLASSES:
        print(f"{name}: {counts[name]} / {TARGET_COUNTS[name]}, still need {shortages[name]}")
    print(f"Quality failures={len(failures)}, exact duplicate groups={len(duplicates)}")
    print(f"Report: {report_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init")
    importer = sub.add_parser("import")
    importer.add_argument("--session", default=datetime.now().strftime("phone_%Y%m%d_%H%M"))
    sub.add_parser("audit")
    args = parser.parse_args()
    if args.command == "init":
        init_inbox()
    elif args.command == "import":
        import_batch(args.session)
    else:
        return audit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
