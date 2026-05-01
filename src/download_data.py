"""
Download and validate the Diabetic Retinopathy Kaggle dataset.
Run: python3 src/download_data.py
Requires ~/.kaggle/kaggle.json with valid API credentials.
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

DATASET_SLUG = "sovitrath/diabetic-retinopathy-224x224-2019-data"
RAW_DIR = Path("data/raw")
EXPECTED_SUBDIR = "gaussian_filtered_images"

EXPECTED_COUNTS = {
    "No_DR": 1805,
    "Mild": 370,
    "Moderate": 999,
    "Severe": 193,
    "Proliferate_DR": 295,
}


def check_kaggle_credentials():
    cred_path = Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        print(f"ERROR: Kaggle credentials not found at {cred_path}")
        print("Download kaggle.json from https://www.kaggle.com/settings -> API -> Create New Token")
        print(f"Then: cp ~/Downloads/kaggle.json {cred_path} && chmod 600 {cred_path}")
        sys.exit(1)
    if oct(cred_path.stat().st_mode)[-3:] != "600":
        os.chmod(cred_path, 0o600)
        print(f"Fixed permissions on {cred_path}")


def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    images_dir = RAW_DIR / EXPECTED_SUBDIR

    if images_dir.exists() and any(images_dir.iterdir()):
        print(f"Dataset already present at {images_dir}, skipping download.")
        return

    print(f"Downloading dataset: {DATASET_SLUG} ...")
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET_SLUG,
         "--path", str(RAW_DIR), "--unzip"],
        capture_output=False,
    )
    if result.returncode != 0:
        print("ERROR: kaggle download failed. Check your credentials and dataset slug.")
        sys.exit(1)
    print("Download complete.")


def find_class_dirs():
    """Locate the 5 class subdirectories regardless of nesting depth."""
    for root, dirs, _ in os.walk(RAW_DIR):
        root_path = Path(root)
        found = {d for d in dirs if d in EXPECTED_COUNTS}
        if len(found) == len(EXPECTED_COUNTS):
            return root_path
    return None


def validate_dataset():
    class_root = find_class_dirs()
    if class_root is None:
        print("ERROR: Could not find the expected class folders.")
        print(f"Expected: {list(EXPECTED_COUNTS.keys())}")
        print(f"Searched under: {RAW_DIR}")
        sys.exit(1)

    print(f"\nFound class folders at: {class_root}")
    print(f"{'Class':<20} {'Expected':>10} {'Found':>10} {'Status':>8}")
    print("-" * 52)

    all_ok = True
    for cls, expected in EXPECTED_COUNTS.items():
        cls_dir = class_root / cls
        found = len(list(cls_dir.glob("*.png"))) if cls_dir.exists() else 0
        status = "OK" if found >= expected - 5 else "MISMATCH"
        if status != "OK":
            all_ok = False
        print(f"{cls:<20} {expected:>10} {found:>10} {status:>8}")

    print()
    if all_ok:
        print("Dataset validation passed.")
    else:
        print("WARNING: Some class counts differ from expected. Proceeding anyway.")

    # Write the resolved class root path for organize_data.py to use
    marker = RAW_DIR / ".class_root"
    marker.write_text(str(class_root))
    print(f"Class root recorded at: {marker}")


if __name__ == "__main__":
    check_kaggle_credentials()
    download_dataset()
    validate_dataset()
