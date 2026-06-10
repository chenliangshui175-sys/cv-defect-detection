"""
Comprehensive Inference Speed Benchmark

Compares PyTorch, ONNX Runtime, and TensorRT inference speeds
with detailed per-stage timing and visualization.
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results" / "benchmark"


def run_benchmark(model_path, imgsz=640, n_warmup=20, n_runs=200):
    """
    Run detailed inference benchmark on a model.

    Returns benchmark metrics dict.
    """
    from ultralytics import YOLO

    model = YOLO(model_path)

    # Generate test batch (single image)
    test_img = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    # Warmup
    print(f"  Warming up ({n_warmup} iterations)...")
    for _ in range(n_warmup):
        model.predict(test_img, imgsz=imgsz, verbose=False)

    # Timed benchmark
    print(f"  Benchmarking ({n_runs} iterations)...")
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model.predict(test_img, imgsz=imgsz, verbose=False, save=False)
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    metrics = {
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_std_ms": float(np.std(latencies)),
        "latency_median_ms": float(np.median(latencies)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_p99_ms": float(np.percentile(latencies, 99)),
        "latency_min_ms": float(np.min(latencies)),
        "latency_max_ms": float(np.max(latencies)),
        "throughput_fps": float(1000 / np.mean(latencies)),
        "n_runs": n_runs,
        "imgsz": imgsz,
    }

    return metrics, latencies


def compare_all_formats(model_base_path, imgsz=640):
    """Compare all available export formats."""
    model_base = Path(model_base_path).with_suffix("")

    formats = {}
    for ext, name in [(".pt", "PyTorch"), (".onnx", "ONNX"), (".engine", "TensorRT")]:
        p = Path(str(model_base) + ext)
        if p.exists():
            formats[name] = str(p)

    if not formats:
        print("[ERROR] No model files found!")
        return None

    all_metrics = {}
    all_latencies = {}

    for name, path in formats.items():
        print(f"\n{'='*50}")
        print(f"[Benchmark] {name}")
        print(f"[Model] {path}")
        metrics, latencies = run_benchmark(path, imgsz=imgsz)
        all_metrics[name] = metrics
        all_latencies[name] = latencies

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_path = RESULTS_DIR / f"benchmark_{timestamp}.json"
    with open(results_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Print comparison
    print(f"\n{'='*70}")
    print("Benchmark Summary")
    print(f"{'='*70}")
    header = f"{'Format':<12} {'Mean (ms)':>10} {'Std (ms)':>10} {'P95 (ms)':>10} {'P99 (ms)':>10} {'FPS':>10}"
    print(header)
    print("-" * 70)
    for name, m in all_metrics.items():
        print(f"{name:<12} {m['latency_mean_ms']:>10.2f} {m['latency_std_ms']:>10.2f} "
              f"{m['latency_p95_ms']:>10.2f} {m['latency_p99_ms']:>10.2f} "
              f"{m['throughput_fps']:>10.1f}")

    # Plot latency distribution
    plot_benchmark_results(all_latencies, all_metrics, timestamp)

    return all_metrics


def plot_benchmark_results(all_latencies, all_metrics, timestamp):
    """Plot latency distributions and comparison charts."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Latency distribution (histogram)
    ax = axes[0]
    colors = {'PyTorch': '#3498db', 'ONNX': '#2ecc71', 'TensorRT': '#e74c3c'}
    for name, latencies in all_latencies.items():
        ax.hist(latencies, bins=30, alpha=0.5, label=name,
                color=colors.get(name, '#999'))
    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel('Frequency')
    ax.set_title('Inference Latency Distribution')
    ax.legend()

    # 2. Bar chart comparison
    ax = axes[1]
    names = list(all_metrics.keys())
    fps_values = [all_metrics[n]['throughput_fps'] for n in names]
    bars = ax.bar(names, fps_values, color=[colors.get(n, '#999') for n in names])
    ax.set_ylabel('Throughput (FPS)')
    ax.set_title('Throughput Comparison')
    for bar, fps in zip(bars, fps_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f'{fps:.1f}', ha='center', fontsize=10)

    # 3. Speedup
    ax = axes[2]
    pytorch_fps = all_metrics.get('PyTorch', {}).get('throughput_fps', 1)
    if pytorch_fps > 0:
        speedups = []
        speedup_names = []
        for n in names:
            if n != 'PyTorch':
                speedups.append(all_metrics[n]['throughput_fps'] / pytorch_fps)
                speedup_names.append(n)
        if speedups:
            ax.bar(speedup_names, speedups,
                   color=[colors.get(n, '#999') for n in speedup_names])
            ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
            ax.set_ylabel('Speedup (x vs PyTorch)')
            ax.set_title('Deployment Speedup')

    plt.tight_layout()
    plot_path = RESULTS_DIR / f"benchmark_{timestamp}.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Plot saved to: {plot_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark model inference speed across formats"
    )
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to model (any format: .pt, .onnx, .engine)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size")
    parser.add_argument("--compare-all", action="store_true",
                        help="Auto-detect and compare all formats (.pt, .onnx, .engine)")
    parser.add_argument("--n-runs", type=int, default=200,
                        help="Number of timed inference runs")
    parser.add_argument("--n-warmup", type=int, default=20,
                        help="Number of warmup runs")
    args = parser.parse_args()

    if args.compare_all:
        compare_all_formats(args.weights, imgsz=args.imgsz)
    else:
        metrics, latencies = run_benchmark(
            args.weights, imgsz=args.imgsz,
            n_warmup=args.n_warmup, n_runs=args.n_runs
        )

        print(f"\n{'='*50}")
        print(f"Benchmark Results")
        print(f"{'='*50}")
        for k, v in metrics.items():
            print(f"  {k}: {v}")

        json_path = RESULTS_DIR / "single_benchmark.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\n[INFO] Results saved to: {json_path}")


if __name__ == "__main__":
    main()
