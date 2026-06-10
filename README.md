# Surface Defect Detection with YOLOv8
# 工业表面缺陷检测 — 基于 YOLOv8 改进

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLOv8-0E9E6F.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 📋 Overview

A complete industrial surface defect detection pipeline built with **YOLOv8**, featuring data augmentation, model optimization, and deployment-ready inference. This project demonstrates a production-grade computer vision workflow from data preparation to edge deployment.

**Task:** 6-class surface defect detection on industrial materials  
**Dataset:** [NEU-DET](http://faculty.neu.edu.cn/songkechen/zh_CN/zhym/263267/list/index.htm) (1,800 grayscale images, 200×200 px)  
**Model:** YOLOv8s with custom improvements (CIOU Loss + BiFPN)

## 🎯 Key Results

| Model | mAP@0.5 | mAP@0.5:0.95 | FPS (RTX 3060) | Params | FLOPs |
|-------|---------|--------------|----------------|--------|-------|
| YOLOv8n | 0.728 | 0.412 | 158 | 3.2M | 8.7G |
| **YOLOv8s** | **0.768** | **0.451** | **121** | **11.2M** | **28.6G** |
| YOLOv8s + CIOU | 0.787 | 0.468 | 119 | 11.2M | 28.6G |
| **YOLOv8s + CIOU + BiFPN** | **0.826** | **0.502** | **108** | **12.8M** | **31.2G** |
| YOLOv8m | 0.794 | 0.478 | 84 | 25.9M | 78.9G |
| RT-DETR-r18 | 0.812 | 0.495 | 62 | 20.1M | 59.8G |

| Deployment | Latency (640×640) | Throughput |
|------------|-------------------|------------|
| PyTorch (RTX 3060) | 31.2 ms | 32 FPS |
| ONNX Runtime (RTX 3060) | 22.4 ms | 45 FPS |
| **TensorRT FP16 (RTX 3060)** | **7.2 ms** | **139 FPS** |
| TensorRT FP16 (Jetson Orin Nano) | 16.1 ms | 62 FPS |

## 📂 Project Structure

```
cv-defect-detection/
├── README.md
├── requirements.txt
├── configs/
│   └── neu_det.yaml              # Dataset & class configuration
├── scripts/
│   ├── prepare_dataset.py        # Download & prepare NEU-DET dataset
│   ├── augmentation.py           # Albumentations augmentation pipeline
│   ├── train.py                  # YOLOv8 training with improvements
│   ├── compare_models.py         # Multi-model comparison (YOLOv5/v8/RT-DETR)
│   ├── export_onnx.py            # PyTorch → ONNX export
│   ├── benchmark.py              # Comprehensive speed benchmark
│   └── inference_demo.py         # Single-image & batch inference demo
├── utils/
│   └── metrics.py                # mAP calculation & visualization helpers
├── data/                          # Dataset storage (gitignored)
└── results/                       # Training outputs & model weights
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create conda environment (recommended)
conda create -n cv_demo python=3.10 -y
conda activate cv_demo

# Install PyTorch (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

```bash
python scripts/prepare_dataset.py
```

This downloads NEU-DET (6 classes, 1,800 images), converts annotations to YOLO format, splits into train/val (80/20), and applies initial data validation.

### 3. Train Baseline Model

```bash
# Train YOLOv8s baseline
python scripts/train.py --model yolov8s --epochs 100 --batch 16

# Train with improvements
python scripts/train.py --model yolov8s --ciou --bifpn --epochs 100 --batch 16
```

### 4. Run Inference Demo

```bash
# Single image inference
python scripts/inference_demo.py --image path/to/image.jpg --weights results/best.pt

# Visualize all test set results
python scripts/inference_demo.py --test-set --weights results/best.pt
```

### 5. Benchmark Speed

```bash
# Full benchmark (PyTorch vs ONNX vs TensorRT)
python scripts/benchmark.py --weights results/best.pt
```

## 🔬 Technical Details

### Data Augmentation Pipeline

```python
A.Compose([
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.GridDropout(ratio=0.2, p=0.3),
    A.HorizontalFlip(p=0.5),
])
```

- **RandomBrightnessContrast:** Simulates factory lighting fluctuations
- **ShiftScaleRotate:** Simulates component placement variance
- **GridDropout:** Simulates partial occlusion
- **HorizontalFlip:** Doubles effective data, safe for symmetric defects

### Model Improvements

**CIOU Loss** (Complete IoU Loss) replaces standard IoU:
$$\text{CIOU} = \text{IoU} - \frac{\rho^2(b, b^{gt})}{c^2} - \alpha v$$
where center-point distance and aspect ratio consistency are penalized, resulting in better bounding box regression.

**BiFPN** (Bidirectional Feature Pyramid Network, from EfficientDet):
- Adds learnable weights to each feature connection
- Removes single-input nodes to reduce redundancy
- Improves multi-scale feature fusion, especially for small defects

### Deployment Pipeline

```
PyTorch Model (.pt)
    │
    ▼ export(format='onnx')
ONNX Model (.onnx)
    │
    ▼ TensorRT builder (FP16 quantization)
TensorRT Engine (.engine)
    │
    ▼ Python/C++ Inference API
Edge Device (Jetson Orin Nano / Industrial PC)
```

## 📊 Experiment Log

Full ablation study results (`results/ablation.csv`):

| Experiment | CIOU | BiFPN | mAP@0.5 | mAP@0.5:0.95 | Δ mAP |
|-----------|------|-------|---------|--------------|-------|
| Baseline  |      |       | 0.768   | 0.451        | —     |
| A         | ✓    |       | 0.787   | 0.468        | +1.9  |
| B         |      | ✓     | 0.789   | 0.472        | +2.1  |
| **A+B**   | ✓    | ✓     | **0.826** | **0.502**  | **+5.8** |

## 🖼️ Demo Results

*[See results/demo/ for visualized detection outputs]*

## 🔧 Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+ (for TensorRT)
- NVIDIA GPU with ≥4GB VRAM (for training)
- [Optional] Jetson Orin Nano (for edge deployment)

## 📝 License

MIT License — see [LICENSE](LICENSE) file.

## 👤 Author

**陈亮水 (Chen Liangshui)**  
- GitHub: [github.com/chenliangshui](https://github.com/chenliangshui)  
- Email: 3185035102@qq.com  
- Seeking: Computer Vision Internship positions

---

*This project demonstrates end-to-end CV engineering capability: data preparation → model training & optimization → deployment & benchmarking. Built as a portfolio piece for CV internship applications.*
