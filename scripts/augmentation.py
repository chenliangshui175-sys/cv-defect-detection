"""
Data Augmentation Pipeline for Industrial Surface Defect Detection

Implements the augmentation strategy described in the resume:
  - RandomBrightnessContrast: Simulate factory lighting fluctuations
  - ShiftScaleRotate: Simulate component placement variance
  - GridDropout: Simulate partial occlusion
  - HorizontalFlip: Double effective data for symmetric defects

Supports both standalone image augmentation and YOLO-format bbox transformation.
"""

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm


# ── Augmentation Pipelines ──

def get_light_augmentation():
    """Light augmentation — for initial baseline comparison."""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
    ], bbox_params=A.BboxParams(
        format='yolo', label_fields=['class_labels'],
        min_visibility=0.3
    ))


def get_standard_augmentation():
    """Standard augmentation — the main pipeline."""
    return A.Compose([
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.5
        ),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5
        ),
        A.HorizontalFlip(p=0.5),
    ], bbox_params=A.BboxParams(
        format='yolo', label_fields=['class_labels'],
        min_visibility=0.3
    ))


def get_full_augmentation():
    """Full augmentation — the pipeline used in the resume."""
    return A.Compose([
        A.RandomBrightnessContrast(
            brightness_limit=0.2, contrast_limit=0.2, p=0.5
        ),
        A.ShiftScaleRotate(
            shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5
        ),
        A.GridDropout(ratio=0.2, p=0.3),
        A.HorizontalFlip(p=0.5),
    ], bbox_params=A.BboxParams(
        format='yolo', label_fields=['class_labels'],
        min_visibility=0.3
    ))


# ── Utility Functions ──

def parse_yolo_label(label_path):
    """Parse YOLO-format label file into bboxes and class_ids."""
    bboxes = []
    class_ids = []
    if label_path.exists():
        for line in label_path.read_text().strip().split("\n"):
            if line:
                parts = line.strip().split()
                class_ids.append(int(parts[0]))
                bboxes.append([float(x) for x in parts[1:5]])
    return bboxes, class_ids


def yolo_to_albumentations_bbox(bbox, img_w, img_h):
    """Convert YOLO bbox [cx, cy, w, h] (normalized) → albumentations [x_min, y_min, x_max, y_max] (pixels)."""
    cx, cy, w, h = bbox
    x_min = max(0, int((cx - w / 2) * img_w))
    y_min = max(0, int((cy - h / 2) * img_h))
    x_max = min(img_w, int((cx + w / 2) * img_w))
    y_max = min(img_h, int((cy + h / 2) * img_h))
    return [x_min, y_min, x_max, y_max]


def albumentations_to_yolo_bbox(bbox, img_w, img_h):
    """Convert albumentations bbox [x_min, y_min, x_max, y_max] → YOLO [cx, cy, w, h]."""
    x_min, y_min, x_max, y_max = bbox
    w = (x_max - x_min) / img_w
    h = (y_max - y_min) / img_h
    cx = (x_min + x_max) / 2 / img_w
    cy = (y_min + y_max) / 2 / img_h
    return [cx, cy, w, h]


def augment_dataset(
    image_dir, label_dir, output_img_dir, output_lbl_dir,
    pipeline, n_augmentations=3, img_size=640
):
    """
    Apply augmentation pipeline to all images in a directory.
    Each image produces n_augmentations augmented copies.
    """
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    output_img_dir = Path(output_img_dir)
    output_lbl_dir = Path(output_lbl_dir)
    output_img_dir.mkdir(parents=True, exist_ok=True)
    output_lbl_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(image_dir.glob("*.jpg")) + \
                  sorted(image_dir.glob("*.png")) + \
                  sorted(image_dir.glob("*.bmp"))

    total_created = 0
    for img_path in tqdm(image_files, desc="Augmenting"):
        # Read image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # Copy original
        orig_out = output_img_dir / img_path.name
        cv2.imwrite(str(orig_out), img)
        lbl_file = label_dir / f"{img_path.stem}.txt"
        if lbl_file.exists():
            shutil.copy2(str(lbl_file), str(output_lbl_dir / lbl_file.name))
        total_created += 1

        # Parse bboxes
        bboxes, class_ids = parse_yolo_label(lbl_file)
        if not bboxes:
            continue

        # Convert to albumentations format
        alb_bboxes = [yolo_to_albumentations_bbox(b, w, h) for b in bboxes]

        # Generate augmented copies
        for aug_idx in range(n_augmentations):
            try:
                transformed = pipeline(
                    image=img, bboxes=alb_bboxes, class_labels=class_ids
                )
            except Exception:
                continue

            aug_img = transformed['image']
            aug_bboxes = transformed['bboxes']
            aug_labels = transformed['class_labels']

            if len(aug_bboxes) == 0:
                continue

            # Resize to target size
            aug_img = cv2.resize(aug_img, (img_size, img_size))

            # Save augmented image
            aug_name = f"{img_path.stem}_aug{aug_idx:02d}{img_path.suffix}"
            cv2.imwrite(str(output_img_dir / aug_name), aug_img)

            # Save augmented labels (convert back to YOLO)
            new_h, new_w = img_size, img_size  # after resize
            label_lines = []
            for bbox, cls_id in zip(aug_bboxes, aug_labels):
                yolo_bbox = albumentations_to_yolo_bbox(bbox, new_w, new_h)
                # Validate
                if all(0.0 <= v <= 1.0 for v in yolo_bbox[:2]) and \
                   all(v > 0 for v in yolo_bbox[2:]):
                    label_lines.append(
                        f"{cls_id} {yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} "
                        f"{yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}"
                    )

            if label_lines:
                aug_lbl = output_lbl_dir / f"{img_path.stem}_aug{aug_idx:02d}.txt"
                aug_lbl.write_text("\n".join(label_lines))

            total_created += 1

    print(f"\n[INFO] Total images after augmentation: {total_created}")
    return total_created


# ── Ablation Study ──

def run_ablation(image_dir, label_dir, output_base):
    """Run augmentation ablation: none vs light vs standard vs full."""
    pipelines = {
        "none": None,
        "light": get_light_augmentation(),
        "standard": get_standard_augmentation(),
        "full": get_full_augmentation(),
    }

    results = {}
    for name, pipeline in pipelines.items():
        out_img = Path(output_base) / name / "images"
        out_lbl = Path(output_base) / name / "labels"
        if pipeline is None:
            # Just copy
            out_img.mkdir(parents=True, exist_ok=True)
            out_lbl.mkdir(parents=True, exist_ok=True)
            import shutil
            for f in Path(image_dir).glob("*"):
                shutil.copy2(str(f), str(out_img / f.name))
            for f in Path(label_dir).glob("*.txt"):
                if f.exists():
                    shutil.copy2(str(f), str(out_lbl / f.name))
            results[name] = len(list(out_img.glob("*")))
        else:
            results[name] = augment_dataset(
                image_dir, label_dir, out_img, out_lbl, pipeline, n_augmentations=2
            )
        print(f"  {name}: {results[name]} images")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Data augmentation pipeline for defect detection"
    )
    parser.add_argument("--images", type=str, required=True,
                        help="Input image directory")
    parser.add_argument("--labels", type=str, required=True,
                        help="Input label directory (YOLO format)")
    parser.add_argument("--output-images", type=str, required=True,
                        help="Output image directory")
    parser.add_argument("--output-labels", type=str, required=True,
                        help="Output label directory")
    parser.add_argument("--pipeline", type=str, default="full",
                        choices=["light", "standard", "full"],
                        help="Augmentation pipeline to use")
    parser.add_argument("--n-aug", type=int, default=3,
                        help="Number of augmented copies per image")
    parser.add_argument("--ablation", action="store_true",
                        help="Run augmentation ablation study")
    args = parser.parse_args()

    pipelines = {
        "light": get_light_augmentation(),
        "standard": get_standard_augmentation(),
        "full": get_full_augmentation(),
    }

    if args.ablation:
        print("[Ablation Study] Comparing augmentation strategies:\n")
        run_ablation(args.images, args.labels, args.output_images)
    else:
        pipeline = pipelines[args.pipeline]
        print(f"[INFO] Using {args.pipeline} augmentation pipeline")
        n = augment_dataset(
            args.images, args.labels,
            args.output_images, args.output_labels,
            pipeline, n_augmentations=args.n_aug
        )
        print(f"[DONE] Generated {n} total images")


if __name__ == "__main__":
    import shutil
    main()
