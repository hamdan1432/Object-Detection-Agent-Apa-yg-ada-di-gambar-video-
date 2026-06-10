"""Configuration settings for Object Detection Agent."""

import os
from dotenv import load_dotenv

load_dotenv()

# Model settings
MODEL_NAME = os.getenv("MODEL_NAME", "yolov8n.pt")

# Device: auto-detect CUDA, fallback to CPU
DEVICE = os.getenv("DEVICE", "cuda")
if DEVICE == "cuda":
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Confidence threshold
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
