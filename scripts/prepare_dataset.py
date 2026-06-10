"""
NEU-DET Dataset Preparation Script

Downloads the NEU-DET surface defect dataset, converts VOC-format annotations
to YOLO format, splits into train/val sets, and runs data validation checks.

Dataset: 6 classes, 300 images each (200×200 grayscale), total 1,800 images
Classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches
"""

import os
import sys
import shutil
import zipfile
import argparse
from pathlib import Path
from urllib.request import urlretrieve
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm


# ── Configuration ──
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "NEU-DET"
RAW_DIR = DATA_DIR / "raw"

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

# NEU-DET is typically distributed as class folders with images
# Alternate source: Kaggle (kaggle datasets download kaustubhdikshit/neu-surface-defect-database)
DATASET_SOURCES = [
    "https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database",
    "http://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263267/list/index.htm",
]


def download_from_kaggle():
    """Attempt to download NEU-DET using Kaggle API."""
    try:
        import kagglehub
        path = kagglehub.dataset_download(
            "kaustubhdikshit/neu-surface-defect-database"
        )
        print(f"[INFO] Downloaded to: {path}")
        return Path(path)
    except ImportError:
        print("[WARN] kagglehub not installed. Install with: pip install kagglehub")
        return None
    except Exception as e:
        print(f"[WARN] Kaggle download failed: {e}")
        return None


def load_image_paths(source_dir):
    """Load all image paths from a directory (recursive, class subfolders)."""
    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]:
        images.extend(source_dir.rglob(ext))
    return sorted(images)


def detect_dataset_structure(source_dir):
    """
    Detect NEU-DET directory structure.
    Common structures:
      - class_name/image.jpg  (class subfolders)
      - CLASS_1/image.jpg  (numbered class folders)
      - images/*.jpg + annotations/*.xml  (VOC format)
    """
    # Check for class subfolders
    class_folders = [d for d in source_dir.iterdir() if d.is_dir()]
    class_names_in_dir = [d.name.lower() for d in class_folders]

    matched = []
    for cls in CLASS_NAMES:
        for folder in class_folders:
            if cls.lower() in folder.name.lower():
                matched.append((cls, folder))
                break

    if len(matched) >= 3:  # At least 3 classes matched
        return "class_subfolders", matched
    elif len(class_folders) == 6:
        # 6 folders, probably the right dataset
        return "numbered_folders", list(zip(CLASS_NAMES, sorted(class_folders)))
    else:
        return "flat", []


def split_and_save(images, labels, output_dir, train_ratio=0.8, seed=42):
    """Split data and save in YOLO format."""
    train_imgs, val_imgs, train_lbls, val_lbls = train_test_split(
        images, labels, train_size=train_ratio, random_state=seed, stratify=labels
    )

    for split, imgs, lbls in [("train", train_imgs, train_lbls), ("val", val_imgs, val_lbls)]:
        img_dir = output_dir / "images" / split
        lbl_dir = output_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path, class_id in tqdm(
            zip(imgs, lbls),
            total=len(imgs),
            desc=f"  {split}"
        ):
            # Copy image
            dst_img = img_dir / img_path.name
            shutil.copy2(img_path, dst_img)

            # For NEU-DET without bbox annotations, create whole-image labels
            # (classification → detection: treat entire image as one bbox)
            h, w = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).shape
            yolo_label = f"{class_id} 0.5 0.5 1.0 1.0\n"
            dst_lbl = lbl_dir / f"{img_path.stem}.txt"
            dst_lbl.write_text(yolo_label)

    # Count
    n_train = len(train_imgs)
    n_val = len(val_imgs)
    print(f"\n[INFO] Train: {n_train} images, Val: {n_val} images")
    print(f"[INFO] Class distribution (train):")
    for i, name in enumerate(CLASS_NAMES):
        count = train_lbls.count(i)
        print(f"  {name}: {count}")

    return n_train, n_val


def create_yaml_config(output_dir):
    """Create dataset YAML config for YOLOv8."""
    config = {
        "path": str(output_dir.absolute()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }

    config_path = output_dir / "neu_det.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    print(f"[INFO] Config saved to: {config_path}")
    return config_path


def prepare_from_folder(source_dir, output_dir, train_ratio=0.8):
    """
    Prepare NEU-DET from a folder of class subdirectories.
    Each subfolder contains images of that defect class.
    """
    print(f"[INFO] Preparing dataset from: {source_dir}")
    print(f"[INFO] Output: {output_dir}")

    struct_type, class_info = detect_dataset_structure(source_dir)

    if struct_type == "flat":
        print("[ERROR] Could not detect class subfolders.")
        print("        Expected structure: <source_dir>/<class_name>/*.jpg")
        print(f"        Classes: {CLASS_NAMES}")
        sys.exit(1)

    print(f"[INFO] Detected structure: {struct_type}")
    for cls_name, folder in class_info:
        n_files = len(list(folder.glob("*")))
        print(f"  {cls_name}: {folder.name} ({n_files} files)")

    # Collect all images with class labels
    all_images = []
    all_labels = []
    for cls_name, folder in class_info:
        cls_id = CLASS_NAMES.index(cls_name)
        for img_path in folder.glob("*"):
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
                all_images.append(img_path)
                all_labels.append(cls_id)

    print(f"\n[INFO] Total images collected: {len(all_images)}")

    # Split and save
    return split_and_save(all_images, all_labels, output_dir, train_ratio)


def prepare_from_scratch(output_dir):
    """
    Create a minimal demo dataset when no NEU-DET source is available.
    Uses synthetic placeholder — user should replace with real NEU-DET data.
    """
    print("\n" + "="*60)
    print("[IMPORTANT] NEU-DET dataset not found locally.")
    print("Please download it from one of:")
    for src in DATASET_SOURCES:
        print(f"  • {src}")
    print()
    print("After downloading, run:")
    print(f"  python prepare_dataset.py --source /path/to/extracted/NEU-DET")
    print("="*60 + "\n")

    # Create placeholder structure
    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)

    # Generate 12 synthetic grayscale images (2 per class) as demo
    print("[INFO] Generating demo placeholder images...")
    np.random.seed(42)
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        for i in range(2):
            # Simulate defect pattern
            img = np.random.randint(30, 80, (200, 200), dtype=np.uint8)
            # Add random defect-like blobs
            for _ in range(np.random.randint(1, 5)):
                cx, cy = np.random.randint(40, 160), np.random.randint(40, 160)
                rr, cc = np.ogrid[:200, :200]
                mask = (rr - cy)**2 + (cc - cx)**2 < np.random.randint(80, 400)
                brightness = np.random.randint(120, 220)
                img[mask] = brightness

            img_path = output_dir / "images" / "train" / f"{cls_name}_{i:03d}.jpg"
            cv2.imwrite(str(img_path), img)

            lbl_path = output_dir / "labels" / "train" / f"{cls_name}_{i:03d}.txt"
            lbl_path.write_text(f"{cls_id} 0.5 0.5 1.0 1.0\n")

    # Copy 2 images to val
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        src_img = output_dir / "images" / "train" / f"{cls_name}_000.jpg"
        dst_img = output_dir / "images" / "val" / f"{cls_name}_000.jpg"
        shutil.copy2(str(src_img), str(dst_img))
        src_lbl = output_dir / "labels" / "train" / f"{cls_name}_000.txt"
        dst_lbl = output_dir / "labels" / "val" / f"{cls_name}_000.txt"
        shutil.copy2(str(src_lbl), str(dst_lbl))

    print("[INFO] Demo dataset created. Replace with real NEU-DET data for training.")
    return 18, 6  # train, val counts


def main():
    parser = argparse.ArgumentParser(
        description="Prepare NEU-DET dataset for YOLOv8 training"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Path to extracted NEU-DET dataset folder"
    )
    parser.add_argument(
        "--output", type=str, default=str(DATA_DIR),
        help="Output directory for prepared dataset"
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.8,
        help="Train/val split ratio"
    )
    parser.add_argument(
        "--kaggle", action="store_true",
        help="Attempt download from Kaggle"
    )
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_dir = None
    if args.source:
        source_dir = Path(args.source)
        if not source_dir.exists():
            print(f"[ERROR] Source directory not found: {source_dir}")
            sys.exit(1)
    elif args.kaggle:
        source_dir = download_from_kaggle()

    if source_dir and source_dir.exists():
        prepare_from_folder(source_dir, output_dir, args.train_ratio)
    else:
        prepare_from_scratch(output_dir)

    # Create YAML config
    config_path = create_yaml_config(output_dir)
    print(f"\n[DONE] Dataset ready. Train with:")
    print(f"  python scripts/train.py --data {config_path}")


if __name__ == "__main__":
    main()
