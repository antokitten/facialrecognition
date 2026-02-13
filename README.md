# 🎯 Real-Time Object Detection with YOLOv5 & OpenVINO

A real-time object detection system that uses your webcam to identify and label objects using the YOLOv5 model accelerated with Intel OpenVINO.

## About the author

Hola — soy Antonio, estudiante de segundo año de Ingeniería en Sistemas. Construí este proyecto para aprender cómo optimizar modelos de detección en dispositivos con recursos limitados y para experimentar con OpenVINO en hardware real.

![screenshot-placeholder](./assets/screenshot-placeholder.png)

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![OpenVINO](https://img.shields.io/badge/OpenVINO-Inference-purple)
![YOLOv5](https://img.shields.io/badge/YOLOv5-ONNX-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Camera-red?logo=opencv)

---

## 📖 How It Works

1. **Camera Capture** — OpenCV opens your webcam and reads frames in real time.
2. **Pre-processing** — Each frame is resized to 640×640, converted from BGR to RGB, and normalized to `[0, 1]`.
3. **Inference** — The YOLOv5s ONNX model runs through OpenVINO, which automatically selects the best available device (NPU → MYRIAD → CPU).
4. **Post-processing** — Detections above a confidence threshold (50%) are filtered. Bounding boxes are extracted from the YOLOv5 output format `(x_center, y_center, width, height)`.
5. **Display** — Bounding boxes and labels with confidence scores are drawn on each frame and shown in a live window.

### Detection Pipeline

```
Webcam Frame → Resize 640x640 → RGB + Normalize → OpenVINO Inference → Filter Detections → Draw Boxes → Display
```

### Device Priority

The system tries to compile the model on the fastest available hardware:

| Priority | Device | Description |
|----------|--------|-------------|
| 1st | NPU | Neural Processing Unit (Intel AI accelerators) |
| 2nd | MYRIAD | Intel Movidius VPU |
| 3rd | CPU | Fallback — works on any machine |

You can override this with the environment variable:
```bash
set OPENVINO_DEVICE_PRIORITY=GPU,CPU
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+**
- **Webcam** connected to your machine
- **YOLOv5s ONNX model** file (`yolov5s.onnx`)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/antokitten/facialrecognition.git
   cd facialrecognition
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install opencv-python numpy openvino
   ```

4. **Download the YOLOv5s ONNX model**

   Export from the official YOLOv5 repo or download a pre-exported file:
   ```bash
   # Option A: Download directly (if available)
   # Place yolov5s.onnx in the project root folder

   # Option B: Export from PyTorch
   git clone https://github.com/ultralytics/yolov5.git
   cd yolov5
   pip install -r requirements.txt
   python export.py --weights yolov5s.pt --include onnx
   # Copy yolov5s.onnx back to the project root
   ```

### Usage

```bash
python detection.py
```

- A window will open showing your webcam feed with detected objects highlighted
- Press **`q`** to quit

---

## 🏷️ Custom Labels

The system supports **80 COCO classes** by default (person, car, dog, cat, etc.).

### Adding Extra Labels

Edit `extra_labels.txt` to add custom object names (one per line):

```
USB flash drive
power bank
headphones
webcam
calculator
```

You can also replace all labels by creating a `labels.txt` file with your full label list.

---

## 📁 Project Structure

```
facialrecognition/
├── detection.py          ← Main script — captures camera, runs inference, displays results
├── extra_labels.txt      ← Additional labels appended to the default COCO classes
├── yolov5s.onnx          ← YOLOv5s model file (you provide this)
├── labels.txt            ← (Optional) Full custom label list — overrides defaults
└── README.md             ← This file
```

---

## ⚙️ Configuration

| Parameter | Value | Location |
|-----------|-------|----------|
| Input size | 640×640 | `detection.py` |
| Confidence threshold | 0.25 (pre-filter) | `detection.py` |
| Score threshold | 0.50 (final) | `detection.py` |
| Device priority | NPU → MYRIAD → CPU | `detection.py` or `OPENVINO_DEVICE_PRIORITY` env var |

---

## ⚠️ Troubleshooting

| Problem | Solution |
|---------|----------|
| `No camera found` | Make sure your webcam is plugged in and not used by another app |
| `Failed to compile on NPU` | Normal — it falls back to CPU automatically |
| `Model file not found` | Place `yolov5s.onnx` in the same folder as `detection.py` |
| `Low FPS` | CPU inference is slower; use a machine with Intel NPU/GPU for better performance |

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
