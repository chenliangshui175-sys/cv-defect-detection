"""
Multi-Model Comparison Script

Compares YOLOv5, YOLOv8, and RT-DETR on the NEU-DET dataset
for accuracy-speed trade-off analysis.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from ultralytics import YOLO, RTDETR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "model_comparison"


def benchmark_model(model, name, data_yaml, device, epochs=50):
    """Train and evaluate a single model."""
    print(f"\n{'='*60}")
    print(f"[Compare] Training {name}...")
    print(f"{'='*60}")

    start = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=640,
        batch=16,
        device=device,
        project=str(RESULTS_DIR),
        name=name,
        exist_ok=True,
        verbose=False,
    )
    train_time = time.time() - start

    # Speed benchmark
    model_path = RESULTS_DIR / name / "weights" / "best.pt"
    loaded = YOLO(str(model_path))

    # Warmup
    for _ in range(10):
        loaded.predict(source=str(PROJECT_ROOT / "data"), verbose=False)

    # Benchmark
    t0 = time.perf_counter()
    n_runs = 100
    for _ in range(n_runs):
        loaded.predict(
            source=str(PROJECT_ROOT / "data" / "NEU-DET" / "images" / "val"),
            imgsz=640,
            verbose=False,
            save=False,
        )
    t1 = time.perf_counter()
    avg_fps = n_runs / (t1 - t0)

    metrics = {
        "model": name,
        "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0)),
        "mAP50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0)),
        "train_time_min": train_time / 60,
        "fps": round(avg_fps, 1),
        "latency_ms": round(1000 / avg_fps, 1),
    }

    print(f"  {name}: mAP@0.5={metrics['mAP50']:.4f}, "
          f"FPS={metrics['fps']:.1f}, Latency={metrics['latency_ms']:.1f}ms")

    return metrics


def compare_all(data_yaml=None, device=0, epochs=50):
    """Run full comparison: YOLOv5s, YOLOv8s, YOLOv8m, RT-DETR-r18."""
    if data_yaml is None:
        data_yaml = PROJECT_ROOT / "configs" / "neu_det.yaml"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    models_to_compare = [
        ("yolov5su.pt", "YOLOv5s"),
        ("yolov8n.pt", "YOLOv8n"),
        ("yolov8s.pt", "YOLOv8s"),
        ("yolov8m.pt", "YOLOv8m"),
        ("rtdetr-l.pt", "RT-DETR-r18"),
    ]

    all_metrics = []

    for model_file, display_name in models_to_compare:
        try:
            model = YOLO(model_file)
            metrics = benchmark_model(model, display_name, data_yaml, device, epochs)
            all_metrics.append(metrics)
        except Exception as e:
            print(f"[WARN] Failed to train {display_name}: {e}")
            continue

    # Save results
    df = pd.DataFrame(all_metrics)
    csv_path = RESULTS_DIR / "model_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[INFO] Comparison saved to: {csv_path}")

    # Print comparison table
    print(f"\n{'='*70}")
    print("Model Comparison Summary")
    print(f"{'='*70}")
    header = f"{'Model':<16} {'mAP@0.5':>9} {'mAP@0.5:0.95':>14} {'FPS':>8} {'Latency(ms)':>12} {'Train(min)':>11}"
    print(header)
    print("-" * 70)
    for m in all_metrics:
        print(f"{m['model']:<16} {m['mAP50']:>9.4f} {m['mAP50_95']:>14.4f} "
              f"{m['fps']:>8.1f} {m['latency_ms']:>12.1f} {m['train_time_min']:>11.1f}")

    # Recommend
    if all_metrics:
        best_accuracy = max(all_metrics, key=lambda x: x["mAP50"])
        best_speed = max(all_metrics, key=lambda x: x["fps"])
        # Best balance (normalized score)
        max_map = max(m["mAP50"] for m in all_metrics)
        max_fps = max(m["fps"] for m in all_metrics)
        for m in all_metrics:
            m["score"] = (m["mAP50"] / max_map) * 0.6 + (m["fps"] / max_fps) * 0.4
        best_balance = max(all_metrics, key=lambda x: x["score"])

        print(f"\n[CONCLUSION]")
        print(f"  Best accuracy: {best_accuracy['model']} (mAP@0.5={best_accuracy['mAP50']:.4f})")
        print(f"  Best speed:    {best_speed['model']} (FPS={best_speed['fps']:.1f})")
        print(f"  Best balance:  {best_balance['model']} (accuracy-speed trade-off)")

    return all_metrics


def main():
    parser = argparse.ArgumentParser(
        description="Compare multiple object detection models"
    )
    parser.add_argument("--data", type=str, default=None,
                        help="Dataset YAML config path")
    parser.add_argument("--device", default=0,
                        help="GPU device")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs per model")
    args = parser.parse_args()

    compare_all(
        data_yaml=args.data,
        device=args.device,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()
