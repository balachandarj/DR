"""
Stratified train/val/test split + offline augmentation.

Order of operations (prevents data leakage):
  1. Split raw images → train+val / test  (75/25 stratified)
  2. Split train+val  → train / val       (90/10 stratified)
  3. Copy files into data/train/, data/val/, data/test/
  4. Augment minority classes in data/train/ ONLY (+500 per class)

Run: python3 src/organize_data.py
"""

import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

RAW_DIR = Path("data/raw")
TRAIN_DIR = Path("data/train")
VAL_DIR = Path("data/val")
TEST_DIR = Path("data/test")

CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferate_DR"]
AUGMENT_TARGET = 500   # extra images added to each minority class
MAJORITY_CLASS = "No_DR"
RANDOM_SEED = 42


def get_class_root() -> Path:
    marker = RAW_DIR / ".class_root"
    if marker.exists():
        return Path(marker.read_text().strip())
    # Fallback: search
    for root, dirs, _ in os.walk(RAW_DIR):
        if all(c in dirs for c in CLASS_NAMES):
            return Path(root)
    print("ERROR: Run src/download_data.py first.")
    sys.exit(1)


def collect_paths(class_root: Path):
    paths, labels = [], []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = class_root / cls
        files = sorted(cls_dir.glob("*.png"))
        paths.extend(files)
        labels.extend([idx] * len(files))
    return paths, labels


def copy_files(file_list, label_list, dest_root: Path):
    dest_root.mkdir(parents=True, exist_ok=True)
    for cls in CLASS_NAMES:
        (dest_root / cls).mkdir(exist_ok=True)

    for path, label in zip(file_list, label_list):
        cls = CLASS_NAMES[label]
        shutil.copy2(path, dest_root / cls / path.name)


def augment_image(img: Image.Image) -> Image.Image:
    """Apply random flip and rotation to a single PIL image."""
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    angle = random.uniform(-20, 20)
    img = img.rotate(angle, expand=False, fillcolor=0)
    return img


def augment_minority_classes(train_dir: Path):
    """Generate +AUGMENT_TARGET images for each non-majority class in train."""
    random.seed(RANDOM_SEED)

    for cls in CLASS_NAMES:
        if cls == MAJORITY_CLASS:
            continue
        cls_dir = train_dir / cls
        existing = sorted(cls_dir.glob("*.png"))
        n_existing = len(existing)
        n_needed = AUGMENT_TARGET

        print(f"  Augmenting {cls}: {n_existing} → {n_existing + n_needed}")
        for i in tqdm(range(n_needed), desc=f"  {cls}", leave=False):
            src = existing[i % n_existing]
            img = Image.open(src).convert("RGB")
            img = augment_image(img)
            out_path = cls_dir / f"aug_{src.stem}_{i:04d}.png"
            img.save(out_path)


def verify_no_overlap(dir_a: Path, dir_b: Path, label: str):
    """Assert that original filenames (no aug_ prefix) don't appear in both splits."""
    def orig_names(d):
        return {
            p.name for p in d.rglob("*.png")
            if not p.name.startswith("aug_")
        }

    overlap = orig_names(dir_a) & orig_names(dir_b)
    if overlap:
        print(f"ERROR: {len(overlap)} files overlap between train and {label}!")
        for f in list(overlap)[:5]:
            print(f"  {f}")
        sys.exit(1)
    print(f"  No overlap between train and {label}. ✓")


def print_split_summary(dirs):
    print("\nSplit summary:")
    for label, d in dirs.items():
        total = sum(len(list((d / cls).glob("*.png"))) for cls in CLASS_NAMES)
        print(f"  {label:<8}: {total:>5} images")
        for cls in CLASS_NAMES:
            n = len(list((d / cls).glob("*.png")))
            print(f"            {cls:<18}: {n}")


if __name__ == "__main__":
    if TRAIN_DIR.exists() and any(TRAIN_DIR.rglob("*.png")):
        print("Splits already exist. Delete data/train/, data/val/, data/test/ to re-run.")
        sys.exit(0)

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    class_root = get_class_root()
    print(f"Using class root: {class_root}")

    all_paths, all_labels = collect_paths(class_root)
    print(f"Total images found: {len(all_paths)}")

    # Step 1: 75% trainval / 25% test
    trainval_paths, test_paths, trainval_labels, test_labels = train_test_split(
        all_paths, all_labels,
        test_size=0.25, stratify=all_labels, random_state=RANDOM_SEED,
    )

    # Step 2: 90% train / 10% val (of the trainval portion)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        trainval_paths, trainval_labels,
        test_size=0.10, stratify=trainval_labels, random_state=RANDOM_SEED,
    )

    print(f"\nCopying {len(train_paths)} train images ...")
    copy_files(train_paths, train_labels, TRAIN_DIR)

    print(f"Copying {len(val_paths)} val images ...")
    copy_files(val_paths, val_labels, VAL_DIR)

    print(f"Copying {len(test_paths)} test images ...")
    copy_files(test_paths, test_labels, TEST_DIR)

    print("\nVerifying split integrity ...")
    verify_no_overlap(TRAIN_DIR, TEST_DIR, "test")
    verify_no_overlap(VAL_DIR, TEST_DIR, "test")

    print("\nAugmenting minority classes in train split ...")
    augment_minority_classes(TRAIN_DIR)

    print_split_summary({"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR})
    print("\nDone. Ready to train.")
