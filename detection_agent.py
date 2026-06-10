"""Object Detection Agent — main entry point.

Accepts an image path → runs YOLOv8 detection → returns annotated image + text summary.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from detector import Detector
from visualizer import draw_boxes
from config import CONFIDENCE_THRESHOLD


class DetectionAgent:
    """High-level agent for object detection on images/videos."""

    def __init__(self):
        self.detector = Detector()

    def detect_image(self, image_path: str) -> tuple[np.ndarray, list[dict]]:
        """Detect objects in an image.

        Args:
            image_path: Path to input image.

        Returns:
            (annotated_image_bgr, detections_list)
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        detections = self.detector.detect(img)
        annotated = draw_boxes(img, detections)
        return annotated, detections

    def detect_image_pil(self, image_path: str) -> tuple[Image.Image, list[dict]]:
        """Like detect_image but returns PIL Image."""
        annotated_bgr, detections = self.detect_image(image_path)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(annotated_rgb), detections

    def summary(self, detections: list[dict]) -> str:
        """Build human-readable detection summary."""
        if not detections:
            return "No objects detected."

        counts: dict[str, int] = {}
        for d in detections:
            counts[d["label"]] = counts.get(d["label"], 0) + 1

        lines = [
            f"Detected {len(detections)} object(s) (threshold ≥ {CONFIDENCE_THRESHOLD}):"
        ]
        for label, count in sorted(counts.items(), key=lambda x: -x[1]):
            lines.append(f"  • {label}: {count}")
        return "\n".join(lines)

    def detect_video(self, video_path: str, output_path: str = "output.mp4"):
        """Process a video frame-by-frame and save annotated output."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_count = 0
        print(f"Processing video: {video_path}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            detections = self.detector.detect(frame)
            annotated = draw_boxes(frame, detections)
            out.write(annotated)
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"  Processed {frame_count} frames...")

        cap.release()
        out.release()
        print(f"Done. Annotated video saved to {output_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python detection_agent.py <image_path> [output_path]")
        sys.exit(1)

    agent = DetectionAgent()
    image_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "annotated.jpg"

    annotated, detections = agent.detect_image(image_path)
    cv2.imwrite(output_path, annotated)
    print(agent.summary(detections))
    print(f"Annotated image saved to {output_path}")


if __name__ == "__main__":
    main()
