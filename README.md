<div align="center">

# 🐘 Elephant Detection

### Real-Time Wildlife Detection using YOLOv8

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?style=flat-square)](https://ultralytics.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)
[![Roboflow](https://img.shields.io/badge/Roboflow-Dataset-6706CE?style=flat-square)](https://roboflow.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

> *Real-time elephant detection from a live camera feed using a custom-trained YOLOv8 model*  
> *on a merged dataset of ~6,287 annotated wildlife images.*

</div>

---

## 🧠 What Is This?

This project trains and deploys a **custom YOLOv8 object detection model** to detect elephants in real time from a webcam or camera feed. It merges four independent Roboflow datasets into a single high-quality training corpus, fine-tunes a YOLOv8n (nano) model, and runs inference with live bounding boxes, confidence scores, and an FPS display.

Use cases include **wildlife monitoring**, **human-elephant conflict early warning systems**, and **conservation tech research**.

---

## ✨ Features

- **📦 Multi-Dataset Merging** — Combines 4 Roboflow elephant datasets (~6,287 images total) into one unified training set with automatic deduplication
- **🏋️ Custom YOLOv8 Training** — Fine-tuned on merged data with CPU-optimized hyperparameters (416px, batch 16, RAM caching)
- **📷 Live Camera Detection** — Real-time inference at 1280×720 with bounding boxes, confidence overlay, and FPS counter
- **🔔 Alert Banner** — Full-width on-screen alert when an elephant is detected in frame
- **⚡ Optimized Pipeline** — Image caching, multi-worker loading, and reduced image size for 3× faster training vs baseline
- **🔧 Setup Verification** — One-command environment check before training

---

## 🗂️ Project Structure

```
elephant-detection/
├── download_dataset.py        # Downloads datasets from Roboflow
├── merge_datasets.py          # Merges 4 datasets into elephant-merged/
├── train_model.py             # Trains YOLOv8n on merged dataset
├── live_elephant_detector.py  # Real-time webcam detection
├── verify_setup.py            # Checks OpenCV, PyTorch, Ultralytics
├── elephant_best.pt           # Trained model weights (best checkpoint)
├── yolov8n.pt                 # YOLOv8 nano base weights
├── elephant-detection--1/     # Raw dataset 1
├── Elephant-Detection-4/      # Raw dataset 2
├── elephant-detection--2/     # Raw dataset 3
├── ELEPHANT-DETECTION-2/      # Raw dataset 4
├── elephant-merged/           # Final merged training dataset
│   ├── train/images/
│   ├── valid/images/
│   ├── test/images/
│   └── data.yaml
└── runs/                      # YOLOv8 training output and metrics
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Webcam (for live detection)
- [Roboflow account](https://roboflow.com) (free tier works for dataset download)

### 1. Clone the repository

```bash
git clone https://github.com/your-username/elephant-detection.git
cd elephant-detection
```

### 2. Install dependencies

```bash
pip install ultralytics opencv-python roboflow torch torchvision
```

### 3. Verify your environment

```bash
python verify_setup.py
```

Expected output:
```
✅ OpenCV version: 4.x.x
✅ PyTorch version: 2.x.x
✅ YOLO imported successfully
✅ All libraries working!
```

---

## 🏋️ Training the Model

### Step 1 — Download the datasets

```bash
python download_dataset.py
```

Downloads the Roboflow elephant detection dataset in YOLOv8 format. Edit this script to point to each dataset you want to include.

### Step 2 — Merge all datasets

```bash
python merge_datasets.py
```

Merges all four dataset splits (train / valid / test) into a single `elephant-merged/` directory and generates a unified `data.yaml`. Duplicate filenames are automatically prefixed with the source dataset name.

### Step 3 — Train the model

```bash
python train_model.py
```

**Training configuration:**

| Parameter | Value | Reason |
|-----------|-------|--------|
| Base model | YOLOv8n | Lightweight, CPU-friendly |
| Epochs | 50 | Sufficient for convergence |
| Image size | 416px | 3× faster than 640px with minimal accuracy drop |
| Batch size | 16 | Maximizes CPU throughput |
| Patience | 15 | Early stopping to prevent overfitting |
| Cache | `True` | Loads images to RAM for faster iteration |
| Workers | 4 | Multi-core data loading |

Trained weights are saved to:
```
runs/detect/elephant_detector/weights/best.pt
```

Copy `best.pt` to the project root as `elephant_best.pt` before running the live detector.

---

## 📷 Live Detection

```bash
python live_elephant_detector.py
```

- Opens your default webcam at **1280×720**
- Runs inference at **75% confidence threshold** (tuned to reduce false positives)
- Draws green bounding boxes with confidence percentage
- Shows a **red alert banner** when any elephant is detected in frame
- Displays a live **FPS** counter
- Press **`Q`** to quit

---

## 📊 Dataset

| Dataset | Source | Format |
|---------|--------|--------|
| elephant-detection--1 | Roboflow / ilakiyaa | YOLOv8 |
| Elephant-Detection-4 | Roboflow | YOLOv8 |
| elephant-detection--2 | Roboflow | YOLOv8 |
| ELEPHANT-DETECTION-2 | Roboflow | YOLOv8 |
| **elephant-merged** | **Combined** | **~6,287 images · 1 class** |

All datasets use YOLOv8 annotation format with a single class: `Elephant`.

---

## 🔧 Configuration

Key parameters to tune in `live_elephant_detector.py`:

```python
MODEL_PATH = 'elephant_best.pt'   # Path to trained weights
CONFIDENCE = 0.75                  # Detection threshold (0.0 – 1.0)
CAMERA     = 0                     # Camera index (0 = default webcam)
```

---

## 🗺️ Roadmap

- [ ] Multi-class wildlife detection (tigers, leopards, rhinos)
- [ ] SMS / push alert integration for field deployment
- [ ] Raspberry Pi / edge device support
- [ ] Night-vision / IR camera compatibility
- [ ] Export to ONNX / TFLite for mobile deployment
- [ ] Web dashboard with detection history and heatmaps

---

## ⚠️ Security Notice

`download_dataset.py` contains a hardcoded Roboflow API key. **Rotate this key immediately** in your Roboflow account settings and switch to environment variables:

```python
import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
```

Store secrets in a `.env` file (already in `.gitignore`) and load with `python-dotenv`.

---

## 🤝 Contributing

Pull requests are welcome! If you have a better elephant dataset, improved training config, or edge-deployment support, open an issue first to discuss the approach.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built for wildlife conservation and human-elephant coexistence research 🐘**

*If this project helps your work, give it a ⭐*

</div>
