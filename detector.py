"""YOLOv8 wrapper for GPU-accelerated object detection."""

import cv2
import numpy as np
from ultralytics import YOLO

from config import MODEL_NAME, DEVICE, CONFIDENCE_THRESHOLD


class Detector:
    """YOLOv8 object detector with GPU acceleration."""

    def __init__(self, model_path: str = MODEL_NAME, device: str = DEVICE):
        self.model = YOLO(model_path)
        self.model.to(device)
        self.device = device
        self.confidence_threshold = CONFIDENCE_THRESHOLD

    def detect(self, image: np.ndarray) -> list[dict]:
        """Run detection on an image.

        Args:
            image: numpy array (H, W, 3) in BGR format.

        Returns:
            List of detection dicts with keys: bbox, label, confidence.
        """
        results = self.model(image, verbose=False)[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            label = results.names[int(box.cls[0])]

            if confidence < self.confidence_threshold:
                continue

            detections.append({
                "bbox": (x1, y1, x2, y2),
                "label": label,
                "confidence": confidence,
            })

        return detections

    def detect_batch(self, images: list[np.ndarray]) -> list[list[dict]]:
        """Run detection on a batch of images."""
        return [self.detect(img) for img in images]
