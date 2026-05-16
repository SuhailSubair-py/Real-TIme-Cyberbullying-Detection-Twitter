"""
Prepare folder-per-class image dataset for training (random train/val/test split).

Source:
  dataset_root/bullying/
  dataset_root/non_bullying/

Output:
  output_root/train/{bullying,non_bullying}
  output_root/val/...
  output_root/test/...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def list_images(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]


def split_counts(total: int, val_ratio: float, test_ratio: float) -> tuple[int, int, int]:
    test_n = int(round(total * test_ratio))
    val_n = int(round(total * val_ratio))
    train_n = max(0, total - val_n - test_n)
    return train_n, val_n, test_n


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare image dataset splits with QC checks")
    parser.add_argument("--dataset-root", required=True, help="Source folder-per-class dataset root")
    parser.add_argument("--output-root", required=True, help="Output split directory")
    parser.add_argument("--classes", nargs="+", default=["bullying", "non_bullying"], help="Class folder names")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy", action="store_true", help="Copy files instead of hardlink")
    args = parser.parse_args()

    random.seed(args.seed)
    dataset_root = Path(args.dataset_root).resolve()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, int | float]] = {}
    duplicate_map: dict[str, list[str]] = defaultdict(list)
    invalid_images: list[str] = []

    for cls in args.classes:
        cls_dir = dataset_root / cls
        if not cls_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {cls_dir}")
        imgs = list_images(cls_dir)
        if not imgs:
            raise ValueError(f"No images found for class '{cls}' in {cls_dir}")

        unique: list[Path] = []
        seen_hashes: set[str] = set()
        for img in imgs:
            if not is_valid_image(img):
                invalid_images.append(str(img))
                continue
            img_hash = sha256_file(img)
            duplicate_map[img_hash].append(str(img))
            if img_hash in seen_hashes:
                continue
            seen_hashes.add(img_hash)
            unique.append(img)

        random.shuffle(unique)
        train_n, val_n, test_n = split_counts(len(unique), args.val_ratio, args.test_ratio)
        splits = {
            "train": unique[:train_n],
            "val": unique[train_n: train_n + val_n],
            "test": unique[train_n + val_n: train_n + val_n + test_n],
        }

        for split_name, items in splits.items():
            dst_dir = output_root / split_name / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in items:
                dst = dst_dir / src.name
                stem, suf = src.stem, src.suffix
                idx = 1
                while dst.exists():
                    dst = dst_dir / f"{stem}_{idx}{suf}"
                    idx += 1
                if args.copy:
                    shutil.copy2(src, dst)
                else:
                    try:
                        dst.hardlink_to(src)
                    except OSError:
                        shutil.copy2(src, dst)

        summary[cls] = {
            "raw_count": len(imgs),
            "usable_count": len(unique),
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
            "duplicate_removed": len(imgs) - len(unique) - sum(1 for p in imgs if str(p) in invalid_images),
        }

    duplicate_groups = [v for v in duplicate_map.values() if len(v) > 1]
    report = {
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "classes": args.classes,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "summary": summary,
        "invalid_images": invalid_images[:200],
        "invalid_images_count": len(invalid_images),
        "duplicate_groups_count": len(duplicate_groups),
    }

    report_path = output_root / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved report: {report_path}")


if __name__ == "__main__":
    main()
