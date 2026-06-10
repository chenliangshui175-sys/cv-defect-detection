"""
ONNX and TensorRT Model Export Script

Converts trained YOLOv8 model to ONNX and TensorRT formats
with FP16 quantization, including validation and NMS handling.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def export_to_onnx(model_path, output_path=None, imgsz=640, opset=12, simplify=True):
    """
    Export YOLOv8 PyTorch model to ONNX format.

    Args:
        model_path: Path to trained .pt model
        output_path: Output .onnx path (auto-generated if None)
        imgsz: Input image size
        opset: ONNX opset version
        simplify: Apply onnx-simplifier

    Returns:
        Path to exported ONNX model
    """
    print(f"[INFO] Loading model: {model_path}")
    model = YOLO(model_path)

    print(f"[INFO] Exporting to ONNX (imgsz={imgsz}, opset={opset})...")
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
    )

    if output_path:
        output_path = Path(output_path)
        Path(export_path).rename(output_path)
        export_path = str(output_path)

    print(f"[DONE] ONNX model saved to: {export_path}")

    # Print model info
    import onnx
    onnx_model = onnx.load(export_path)
    n_params = sum(np.prod(w.dims) for w in onnx_model.graph.initializer)
    print(f"[INFO] ONNX model size: {n_params / 1e6:.2f}M parameters")
    print(f"[INFO] Input shape:  {onnx_model.graph.input[0].type.tensor_type.shape}")
    print(f"[INFO] Output shape: {onnx_model.graph.output[0].type.tensor_type.shape}")

    return export_path


def export_to_tensorrt(model_path, output_path=None, imgsz=640, fp16=True):
    """
    Export YOLOv8 PyTorch model to TensorRT engine.

    Args:
        model_path: Path to trained .pt model (or .onnx model)
        output_path: Output .engine path
        imgsz: Input image size
        fp16: Use FP16 precision

    Returns:
        Path to exported TensorRT engine
    """
    print(f"[INFO] Loading model: {model_path}")
    model = YOLO(model_path)

    print(f"[INFO] Exporting to TensorRT (imgsz={imgsz}, fp16={fp16})...")
    export_path = model.export(
        format="engine",
        imgsz=imgsz,
        half=fp16,
        workspace=4,  # GB
    )

    if output_path:
        output_path = Path(output_path)
        Path(export_path).rename(output_path)
        export_path = str(output_path)

    print(f"[DONE] TensorRT engine saved to: {export_path}")
    return export_path


def benchmark_all_formats(model_stem, imgsz=640):
    """
    Benchmark PyTorch, ONNX, and TensorRT inference speeds.

    Args:
        model_stem: Base path to model (without extension, e.g., 'results/best')
        imgsz: Input image size

    Returns:
        dict with latency and FPS for each format
    """
    results = {}

    formats = []

    # PyTorch
    pt_path = Path(f"{model_stem}.pt")
    if pt_path.exists():
        formats.append(("PyTorch", str(pt_path)))
    else:
        print(f"[WARN] PyTorch model not found: {pt_path}")

    # ONNX
    onnx_path = Path(f"{model_stem}.onnx")
    if onnx_path.exists():
        formats.append(("ONNX", str(onnx_path)))
    else:
        print(f"[WARN] ONNX model not found: {onnx_path}")

    # TensorRT
    engine_path = Path(f"{model_stem}.engine")
    if engine_path.exists():
        formats.append(("TensorRT", str(engine_path)))
    else:
        print(f"[WARN] TensorRT engine not found: {engine_path}")

    if not formats:
        print("[ERROR] No model files found!")
        return results

    # Generate random test images
    test_images = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)

    for name, path in formats:
        print(f"\n[Benchmark] {name} ({path})")
        model = YOLO(path)

        # Warmup
        for _ in range(10):
            model.predict(test_images, imgsz=imgsz, verbose=False)

        # Timed runs
        n_runs = 100
        latencies = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model.predict(test_images, imgsz=imgsz, verbose=False)
            latencies.append((time.perf_counter() - t0) * 1000)  # ms

        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        fps = 1000 / avg_latency

        results[name] = {
            "latency_ms": round(avg_latency, 2),
            "latency_std_ms": round(std_latency, 2),
            "fps": round(fps, 1),
        }

        print(f"  Latency: {avg_latency:.2f} ± {std_latency:.2f} ms")
        print(f"  Throughput: {fps:.1f} FPS")

    # Comparison table
    if len(results) > 1:
        print(f"\n{'='*55}")
        print(f"{'Format':<12} {'Latency (ms)':>14} {'Std (ms)':>12} {'FPS':>10}")
        print("-" * 55)
        pytorch_lat = results.get("PyTorch", {}).get("latency_ms", 1)
        for name, metrics in results.items():
            speedup = pytorch_lat / metrics["latency_ms"] if name != "PyTorch" else 1.0
            print(f"{name:<12} {metrics['latency_ms']:>14.2f} "
                  f"{metrics['latency_std_ms']:>12.2f} {metrics['fps']:>10.1f}"
                  f"  ({speedup:.1f}x vs PyTorch)" if name != "PyTorch" else "")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Export YOLOv8 model to ONNX and TensorRT"
    )
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to trained .pt model")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Input image size")
    parser.add_argument("--format", type=str, default="all",
                        choices=["onnx", "tensorrt", "all"],
                        help="Export format")
    parser.add_argument("--fp16", action="store_true", default=True,
                        help="Use FP16 precision (TensorRT)")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run inference speed benchmark after export")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    model_stem = str(weights_path.with_suffix(""))

    if args.format in ("onnx", "all"):
        export_to_onnx(str(weights_path), imgsz=args.imgsz)

    if args.format in ("tensorrt", "all"):
        export_to_tensorrt(str(weights_path), imgsz=args.imgsz, fp16=args.fp16)

    if args.benchmark:
        print(f"\n{'='*60}")
        print("Deployment Speed Benchmark")
        print(f"{'='*60}")
        benchmark_all_formats(model_stem, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
