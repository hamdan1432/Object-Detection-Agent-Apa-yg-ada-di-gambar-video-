#!/usr/bin/env bash
set -euo pipefail

echo "=== Object Detection Agent Setup ==="

# Create virtual environment
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
fi

source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Pre-download YOLOv8n model
echo "Downloading YOLOv8n model..."
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

echo ""
echo "=== Setup complete ==="
echo "Activate: source venv/bin/activate"
echo "Run:      python detection_agent.py <image_path>"
