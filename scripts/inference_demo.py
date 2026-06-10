"""
YOLOv8 Inference Demo Script

Performs single-image and batch inference with bounding box visualization
and confidence filtering. Supports all model formats (.pt, .onnx, .engine).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# Class colors (BGR)
CLASS_COLORS = [
    (255, 0, 0),     # Blue  - crazing
    (0, 255, 0),     # Green - inclusion
    (0, 0, 255),     # Red   - patches
    (255, 255, 0),   # Cyan  - pitted_surface
    (255, 0, 255),   # Purple - rolled-in_scale
    (0, 255, 255),   # Yellow - scratches
]

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches",
]


def draw_boxes(image, results, conf_thresh=0.25, line_width=2):
    """Draw detection bounding boxes on image."""
    img = image.copy()

    if results[0].boxes is None:
        return img

    boxes = results[0].boxes
    for box in boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue

        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)

        label = f"{CLASS_NAMES[cls_id]}: {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


def infer_single_image(model, image_path, output_dir, conf_thresh=0.25):
    """Run inference on a single image and save visualization."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[ERROR] Cannot read image: {image_path}")
        return

    print(f"[INFO] Image: {image_path} ({image.shape[1]}x{image.shape[0]})")

    results = model.predict(image, imgsz=640, conf=conf_thresh, verbose=False)
    result_img = draw_boxes(image, results, conf_thresh=conf_thresh)

    # Count detections
    n_detections = len(results[0].boxes) if results[0].boxes is not None else 0
    print(f"[INFO] Detections: {n_detections}")

    # Print detection details
    if results[0].boxes is not None:
        for i, box in enumerate(results[0].boxes):
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            print(f"  [{i+1}] {CLASS_NAMES[cls_id]:<18} conf={conf:.3f}  "
                  f"bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")

    # Save
    out_path = output_dir / f"result_{Path(image_path).name}"
    cv2.imwrite(str(out_path), result_img)
    print(f"[INFO] Saved: {out_path}")


def infer_test_set(model, test_dir, output_dir, conf_thresh=0.25):
    """Run inference on all images in a directory."""
    test_dir = Path(test_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_files = sorted(
        f for f in test_dir.rglob("*") if f.suffix.lower() in image_extensions
    )

    print(f"[INFO] Found {len(image_files)} images in {test_dir}")

    all_detections = {}
    for img_path in image_files:
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        results = model.predict(image, imgsz=640, conf=conf_thresh, verbose=False)
        result_img = draw_boxes(image, results, conf_thresh=conf_thresh)

        rel_path = img_path.relative_to(test_dir)
        out_path = output_dir / f"{rel_path.stem}_detected{rel_path.suffix}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), result_img)

        n_det = len(results[0].boxes) if results[0].boxes is not None else 0
        all_detections[str(rel_path)] = n_det

    # Summary
    total_detections = sum(all_detections.values())
    images_with_detections = sum(1 for v in all_detections.values() if v > 0)
    print(f"\n[DONE] Processed {len(image_files)} images")
    print(f"  Total detections: {total_detections}")
    print(f"  Images with detections: {images_with_detections}/{len(image_files)}")
    print(f"  Avg detections per image: {total_detections / max(len(image_files), 1):.1f}")
    print(f"  Results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8 inference demo with visualization"
    )
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to model weights (.pt, .onnx, .engine)")
    parser.add_argument("--image", type=str, default=None,
                        help="Single image path for inference")
    parser.add_argument("--test-set", action="store_true",
                        help="Run inference on entire test set")
    parser.add_argument("--test-dir", type=str,
                        default="data/NEU-DET/images/val",
                        help="Test set directory")
    parser.add_argument("--output", type=str, default="results/demo",
                        help="Output directory for visualizations")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size")
    args = parser.parse_args()

    # Load model
    print(f"[INFO] Loading model: {args.weights}")
    model = YOLO(args.weights)

    if args.image:
        infer_single_image(model, args.image, args.output, conf_thresh=args.conf)
    elif args.test_set:
        infer_test_set(model, args.test_dir, args.output, conf_thresh=args.conf)
    else:
        print("[INFO] No input specified. Use --image or --test-set.")
        print("Example:")
        print("  python inference_demo.py --weights results/best.pt --image test.jpg")
        print("  python inference_demo.py --weights results/best.pt --test-set")


if __name__ == "__main__":
    main()
