import os
import cv2
import numpy as np
from openvino.runtime import Core

# Default COCO labels (80 classes)
default_labels = ["person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat","traffic light",
          "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
          "elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
          "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
          "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
          "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","sofa",
          "pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse","remote","keyboard",
          "cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors",
          "teddy bear","hair drier","toothbrush"]

# Allow loading labels from `labels.txt` or appending `extra_labels.txt` placed next to this script.
base_dir = os.path.dirname(__file__)
labels = []
labels_path = os.path.join(base_dir, "labels.txt")
extra_labels_path = os.path.join(base_dir, "extra_labels.txt")
if os.path.exists(labels_path):
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = [line.strip() for line in f if line.strip()]
else:
    labels = default_labels.copy()

if os.path.exists(extra_labels_path):
    with open(extra_labels_path, "r", encoding="utf-8") as f:
        extras = [line.strip() for line in f if line.strip()]
        for e in extras:
            if e not in labels:
                labels.append(e)

# Initialize OpenVINO
ie = Core()
model = ie.read_model("yolov5s.onnx")

# Try device priority: attempt to compile on NPU first, then fall back.
# Override via environment variable OPENVINO_DEVICE_PRIORITY (comma-separated).
device_priority = os.environ.get("OPENVINO_DEVICE_PRIORITY", "NPU,MYRIAD,CPU").split(",")
compiled_model = None
used_device = None
errors = []
for dev in device_priority:
    dev = dev.strip()
    if not dev:
        continue
    try:
        compiled_model = ie.compile_model(model, device_name=dev)
        used_device = dev
        print(f"Model compiled on device: {dev}")
        break
    except Exception as e:
        errors.append((dev, str(e)))
        print(f"Failed to compile on {dev}: {e}")

if compiled_model is None:
    try:
        compiled_model = ie.compile_model(model, device_name="CPU")
        used_device = "CPU"
        print("Falling back to CPU")
    except Exception as e:
        msg = "Failed to compile model on any device. Errors:\n"
        for d, er in errors:
            msg += f"{d}: {er}\n"
        raise RuntimeError(msg)

input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess: resize, convert BGR->RGB and normalize to 0..1
    img = cv2.resize(frame, (640, 640))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    blob = img_rgb.transpose(2, 0, 1)[np.newaxis, :].astype(np.float32) / 255.0

    # Inference
    results = compiled_model([blob])[output_layer]  # shape: [1, N, 85]
    results = results[0]  # remove batch dim

    for det in results:
        conf = float(det[4])
        if conf <= 0.25:
            continue
        scores = det[5:]
        class_id = int(np.argmax(scores))
        class_score = float(scores[class_id])
        score = conf * class_score
        if score <= 0.5:
            continue

        # YOLOv5 outputs are (x_center, y_center, width, height) relative to the input image
        cx, cy, w, h = det[:4]
        x1 = int(cx - w / 2)
        y1 = int(cy - h / 2)
        x2 = int(cx + w / 2)
        y2 = int(cy + h / 2)

        # Clip to resized image size (640x640)
        x1 = max(0, min(x1, img.shape[1] - 1))
        y1 = max(0, min(y1, img.shape[0] - 1))
        x2 = max(0, min(x2, img.shape[1] - 1))
        y2 = max(0, min(y2, img.shape[0] - 1))

        label = f"{labels[class_id]} {score:.2f}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("YOLOv5 Detection", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
