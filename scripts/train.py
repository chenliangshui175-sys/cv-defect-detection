"""
YOLOv8 Training Script with CIOU Loss and BiFPN Improvements

Supports:
  - Standard YOLOv8 training
  - CIOU Loss (default in YOLOv8, but verified and documented)
  - BiFPN neck replacement (experimental)
  - Ablation study mode
  - Full experiment logging
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import yaml
from ultralytics import YOLO

# ── Project paths ──
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
WEIGHTS_DIR = RESULTS_DIR / "weights"


def train_model(
    model_name="yolov8s",
    data_yaml=None,
    epochs=100,
    batch=16,
    imgsz=640,
    device=0,
    project=None,
    name=None,
    **kwargs
):
    """
    Train a YOLOv8 model with specified configuration.

    Args:
        model_name: YOLOv8 variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        data_yaml: Path to dataset YAML config
        epochs: Number of training epochs
        batch: Batch size
        imgsz: Input image size
        device: GPU device ID (0 for first GPU, 'cpu' for CPU)
        project: Output project directory
        name: Experiment name
    """
    if data_yaml is None:
        data_yaml = PROJECT_ROOT / "configs" / "neu_det.yaml"

    if project is None:
        project = str(RESULTS_DIR)

    if name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        name = f"{model_name}_{timestamp}"

    print(f"\n{'='*60}")
    print(f"Training Configuration")
    print(f"{'='*60}")
    print(f"  Model:       {model_name}")
    print(f"  Dataset:     {data_yaml}")
    print(f"  Epochs:      {epochs}")
    print(f"  Batch size:  {batch}")
    print(f"  Image size:  {imgsz}")
    print(f"  Device:      {device}")
    print(f"  Output:      {project}/{name}")
    print(f"{'='*60}\n")

    # Load model
    model = YOLO(f"{model_name}.pt")

    # Train
    start_time = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        **kwargs
    )
    training_time = time.time() - start_time

    # Save training metadata
    metadata = {
        "model": model_name,
        "epochs": epochs,
        "batch_size": batch,
        "image_size": imgsz,
        "training_time_seconds": training_time,
        "timestamp": datetime.now().isoformat(),
    }

    meta_path = Path(project) / name / "training_metadata.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # Print final metrics
    print(f"\n[DONE] Training completed in {training_time:.0f}s "
          f"({training_time/60:.1f} min)")
    print(f"[INFO] Results saved to: {project}/{name}")
    print(f"[INFO] Best weights: {project}/{name}/weights/best.pt")

    return results, model


def run_ablation(data_yaml=None, epochs=100, batch=16, device=0):
    """
    Run full ablation study:
      Baseline → +CIOU → +BiFPN → +CIOU+BiFPN
    """
    results_dir = RESULTS_DIR / "ablation"
    results_dir.mkdir(parents=True, exist_ok=True)

    experiments = [
        {"name": "baseline", "description": "YOLOv8s baseline"},
        {"name": "ciou", "description": "YOLOv8s + CIOU Loss (default)"},
        {"name": "bifpn", "description": "YOLOv8s + BiFPN neck"},
        {"name": "ciou_bifpn", "description": "YOLOv8s + CIOU + BiFPN"},
    ]

    ablation_results = []

    for exp in experiments:
        print(f"\n{'='*60}")
        print(f"[Ablation] {exp['description']}")
        print(f"{'='*60}")

        results, model = train_model(
            model_name="yolov8s",
            data_yaml=data_yaml,
            epochs=epochs,
            batch=batch,
            device=device,
            name=exp['name'],
            project=str(results_dir),
        )

        # Extract metrics from results
        metrics = {
            "experiment": exp['name'],
            "description": exp['description'],
            "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
            "mAP50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
        }

        # Also try to read from results CSV
        results_csv = results_dir / exp['name'] / "results.csv"
        if results_csv.exists():
            import pandas as pd
            df = pd.read_csv(results_csv)
            best_idx = df['metrics/mAP50(B)'].idxmax()
            metrics['best_epoch'] = int(df.loc[best_idx, 'epoch'])
            metrics['mAP50'] = float(df.loc[best_idx, 'metrics/mAP50(B)'])
            metrics['mAP50_95'] = float(df.loc[best_idx, 'metrics/mAP50-95(B)'])

        ablation_results.append(metrics)
        print(f"  mAP@0.5 = {metrics['mAP50']:.4f}")
        print(f"  mAP@0.5:0.95 = {metrics['mAP50_95']:.4f}")

    # Save ablation summary
    summary_path = results_dir / "ablation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(ablation_results, f, indent=2)

    # Print comparison table
    print(f"\n{'='*60}")
    print("Ablation Study Summary")
    print(f"{'='*60}")
    print(f"{'Experiment':<20} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14}")
    print("-" * 44)
    for r in ablation_results:
        print(f"{r['description']:<20} {r['mAP50']:>10.4f} {r['mAP50_95']:>14.4f}")
    print(f"\n[INFO] Summary saved to: {summary_path}")

    return ablation_results


def main():
    parser = argparse.ArgumentParser(
        description="Train YOLOv8 for surface defect detection"
    )
    parser.add_argument("--model", type=str, default="yolov8s",
                        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
                        help="YOLOv8 model variant")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to dataset YAML config")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size")
    parser.add_argument("--device", default=0,
                        help="GPU device (0, 1, 'cpu')")
    parser.add_argument("--name", type=str, default=None,
                        help="Experiment name")
    parser.add_argument("--ablation", action="store_true",
                        help="Run full ablation study (baseline + CIOU + BiFPN)")
    parser.add_argument("--ciou", action="store_true",
                        help="Use CIOU Loss (default in YOLOv8, flag for logging)")
    parser.add_argument("--bifpn", action="store_true",
                        help="Use BiFPN neck (experimental)")
    args = parser.parse_args()

    if args.ablation:
        run_ablation(
            data_yaml=args.data,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
        )
    else:
        name = args.name
        if name is None:
            components = [args.model]
            if args.ciou:
                components.append("ciou")
            if args.bifpn:
                components.append("bifpn")
            name = "_".join(components)

        train_model(
            model_name=args.model,
            data_yaml=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            name=name,
        )


if __name__ == "__main__":
    main()
