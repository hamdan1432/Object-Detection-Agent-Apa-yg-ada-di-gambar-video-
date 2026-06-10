# Object Detection Agent — "Apa yang ada di gambar/video?"

GPU-accelerated object detection agent using **YOLOv8**. Detects objects in images and videos, annotates them with bounding boxes, and provides a text summary.

## Features

- 🚀 **YOLOv8** — state-of-the-art real-time object detection
- ⚡ **GPU acceleration** — auto-detects CUDA, falls back to CPU
- 🖼️ **Image detection** — single image → annotated output + summary
- 🎬 **Video processing** — frame-by-frame detection → annotated MP4
- 📋 **Text summary** — counts detected objects by class
- 🐍 **Easy integration** — import `DetectionAgent` in your own code

## Quickstart

```bash
# 1. Setup (virtual env + deps + model download)
chmod +x setup.sh && ./setup.sh

# 2. Activate environment
source venv/bin/activate

# 3. Detect objects in an image
python detection_agent.py path/to/image.jpg
```

Output: `annotated.jpg` (bounding boxes drawn) + detection summary printed.

## Usage

### CLI

```bash
python detection_agent.py <image_path> [output_path]
```

### As a library

```python
from detection_agent import DetectionAgent

agent = DetectionAgent()

# Image detection → PIL Image + detections list
annotated_img, detections = agent.detect_image_pil("photo.jpg")
print(agent.summary(detections))

# Video processing
agent.detect_video("input.mp4", "output.mp4")
```

### Demo script

```bash
python examples/demo.py path/to/image.jpg
```

## Configuration

Edit `.env` (copy from `.env.example`):

| Variable             | Default     | Description                               |
|----------------------|-------------|-------------------------------------------|
| `MODEL_NAME`         | yolov8n.pt | YOLOv8 model variant (n, s, m, l, x)     |
| `DEVICE`             | cuda       | `cuda` or `cpu` (auto-detect GPU)         |
| `CONFIDENCE_THRESHOLD` | 0.5       | Minimum confidence to report a detection  |

## Project Structure

```
object-detection-agent/
├── detection_agent.py   # Main agent entry point
├── detector.py          # YOLOv8 inference wrapper
├── visualizer.py        # Bounding box drawing
├── config.py            # Configuration loader
├── requirements.txt     # Python dependencies
├── setup.sh             # One-shot setup script
├── .env.example         # Configuration template
├── .gitignore
├── README.md
└── examples/
    └── demo.py          # Usage demo
```

## Requirements

- Python 3.9+
- PyTorch (CUDA optional but recommended)
- See `requirements.txt` for full list
