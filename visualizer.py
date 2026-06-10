"""Visualization utilities for drawing bounding boxes."""

import cv2
import numpy as np

# Colour palette (BGR)
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255),
    (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (128, 0, 0), (0, 128, 0), (0, 0, 128),
    (128, 128, 0), (128, 0, 128), (0, 128, 128),
]


def _get_color(seed: int) -> tuple[int, int, int]:
    """Deterministic colour from a seed (class index)."""
    return COLORS[seed % len(COLORS)]


def draw_boxes(
    image: np.ndarray,
    detections: list[dict],
    show_confidence: bool = True,
) -> np.ndarray:
    """Draw bounding boxes and labels on an image copy.

    Args:
        image: Input image (H, W, 3) BGR.
        detections: List from Detector.detect().
        show_confidence: Whether to append confidence %.

    Returns:
        Annotated image copy.
    """
    annotated = image.copy()

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = det["confidence"]
        color = _get_color(i)

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Label text
        text = f"{label}"
        if show_confidence:
            text += f" {conf:.2%}"

        # Text background
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            annotated, text, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )

    return annotated
