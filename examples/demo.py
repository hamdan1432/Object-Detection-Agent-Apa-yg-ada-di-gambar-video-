#!/usr/bin/env python3
"""Demo: detect objects in an image and display results."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detection_agent import DetectionAgent


def main():
    if len(sys.argv) < 2:
        print("Usage: python demo.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    agent = DetectionAgent()

    # Detect and get annotated PIL image + text summary
    annotated_img, detections = agent.detect_image_pil(image_path)

    print(agent.summary(detections))

    # Save annotated image
    out_path = "annotated_demo.jpg"
    annotated_img.save(out_path)
    print(f"Annotated image saved to {out_path}")

    # Show image (if headless, skip)
    try:
        annotated_img.show()
    except Exception:
        pass  # No display available


if __name__ == "__main__":
    main()
