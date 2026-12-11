"""Real-Time Object Detection Using YOLOv8 and OpenCV.

Connects to a mobile camera feed (via a virtual camera device index or a
network stream URL) and detects five everyday objects in real time using a
pre-trained YOLOv8 model: Person, Laptop, Bottle, Keyboard, and Remote.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, Tuple, Union

import cv2
import numpy as np
from ultralytics import YOLO

DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONFIDENCE = 0.40
WINDOW_NAME = "Real-Time Object Detection - YOLOv8 & OpenCV"
MAX_CONSECUTIVE_READ_FAILURES = 30
READ_RETRY_DELAY_SECONDS = 0.05

# Five required COCO object categories (lowercase names as defined in YOLOv8/COCO)
TARGET_CLASS_NAMES = ("person", "laptop", "bottle", "keyboard", "remote")

# Distinct BGR colors per category for clear bounding boxes
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (70, 200, 90),
    "laptop": (230, 145, 50),
    "bottle": (45, 165, 245),
    "keyboard": (195, 90, 175),
    "remote": (70, 80, 235),
}


def parse_camera_source(raw_source: str) -> Union[int, str]:
    """Parse camera source into a device index (int) or stream URL/path (str)."""
    cleaned = raw_source.strip()
    if not cleaned:
        raise ValueError(
            "Camera source cannot be empty. Provide a device index (e.g., 0, 1) "
            "or a network stream URL (e.g., http://192.168.1.10:8080/video)."
        )

    if cleaned.isdigit():
        return int(cleaned)

    return cleaned


def resolve_target_class_ids(model: YOLO) -> Dict[int, str]:
    """Resolve the model's class IDs for the five required object categories."""
    names = model.names
    if isinstance(names, list):
        id_to_name = {idx: str(name) for idx, name in enumerate(names)}
    elif isinstance(names, dict):
        id_to_name = {int(idx): str(name) for idx, name in names.items()}
    else:
        raise ValueError("Loaded YOLOv8 model does not expose a valid class name mapping.")

    name_to_id = {name.lower(): idx for idx, name in id_to_name.items()}
    missing = [name for name in TARGET_CLASS_NAMES if name not in name_to_id]
    if missing:
        raise ValueError(
            f"Model is missing required COCO classes: {', '.join(missing)}. "
            f"Use a standard pre-trained YOLOv8 COCO model such as '{DEFAULT_MODEL}'."
        )

    return {name_to_id[name]: name for name in TARGET_CLASS_NAMES}


def open_camera(source: Union[int, str]) -> cv2.VideoCapture:
    """Open the configured camera device or network stream and verify frames arrive."""
    cap = cv2.VideoCapture(source)

    # On Windows, virtual cameras sometimes require the DirectShow backend.
    if not cap.isOpened() and isinstance(source, int) and sys.platform == "win32":
        cap.release()
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        raise ConnectionError(
            f"Failed to open camera source '{source}'.\n"
            "Troubleshooting:\n"
            "  - For a network stream (e.g., IP Webcam / DroidCam): verify the phone and "
            "computer are on the same network and the stream URL is reachable.\n"
            "  - For a virtual camera (e.g., DroidCam / Iriun / Camo): confirm the virtual "
            "camera app is running and try another index (0, 1, or 2)."
        )

    # Keep the capture buffer small to minimize latency on live streams.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        cap.release()
        raise ConnectionError(
            f"Connected to camera source '{source}', but could not read an initial frame.\n"
            "Check that no other application is locking the camera and that the stream is active."
        )

    return cap


def draw_detections(
    frame: np.ndarray,
    result,
    target_classes: Dict[int, str],
) -> np.ndarray:
    """Draw bounding boxes, class names, and confidence scores for target objects."""
    if result.boxes is None or len(result.boxes) == 0:
        return frame

    frame_height, frame_width = frame.shape[:2]

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        if class_id not in target_classes:
            continue

        class_name = target_classes[class_id]
        confidence = float(box.conf[0].item())

        x1, y1, x2, y2 = (int(round(coord)) for coord in box.xyxy[0].tolist())
        x1 = max(0, min(x1, frame_width - 1))
        y1 = max(0, min(y1, frame_height - 1))
        x2 = max(0, min(x2, frame_width - 1))
        y2 = max(0, min(y2, frame_height - 1))

        color = CLASS_COLORS.get(class_name, (0, 220, 0))
        label = f"{class_name.capitalize()} {confidence:.2f}"

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background and text positioned cleanly next to the box
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        label_top = y1 - text_h - baseline - 8
        if label_top < 0:
            label_top = y1 + 4
        label_bottom = label_top + text_h + baseline + 6
        label_right = min(frame_width - 1, x1 + text_w + 10)

        cv2.rectangle(frame, (x1, label_top), (label_right, label_bottom), color, cv2.FILLED)
        cv2.putText(
            frame,
            label,
            (x1 + 5, label_bottom - baseline - 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return frame


def run_detection(
    source: Union[int, str],
    model_path: str = DEFAULT_MODEL,
    confidence: float = DEFAULT_CONFIDENCE,
) -> None:
    """Continuously capture frames from the camera and run filtered YOLOv8 detection."""
    print(f"Loading pre-trained YOLOv8 model '{model_path}'...")
    model = YOLO(model_path)
    target_classes = resolve_target_class_ids(model)
    target_class_ids = sorted(target_classes.keys())

    print(f"Connecting to camera source: {source}")
    cap = open_camera(source)
    print(
        "Detection started for: "
        + ", ".join(name.capitalize() for name in TARGET_CLASS_NAMES)
    )
    print("Press 'q' or 'Esc' in the video window to quit.")

    consecutive_failures = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    raise ConnectionError(
                        f"Lost connection to camera source '{source}' after "
                        f"{MAX_CONSECUTIVE_READ_FAILURES} consecutive failed frame reads."
                    )
                time.sleep(READ_RETRY_DELAY_SECONDS)
                continue

            consecutive_failures = 0

            results = model.predict(
                source=frame,
                conf=confidence,
                classes=target_class_ids,
                verbose=False,
            )

            annotated_frame = draw_detections(frame, results[0], target_classes)
            cv2.imshow(WINDOW_NAME, annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Real-Time Object Detection Using YOLOv8 and OpenCV "
            "(Person, Laptop, Bottle, Keyboard, Remote)."
        )
    )
    parser.add_argument(
        "-s",
        "--source",
        default=os.getenv("CAMERA_SOURCE", "0"),
        help=(
            "Camera source: virtual camera device index (e.g., 0, 1) or mobile "
            "network stream URL (e.g., http://192.168.1.10:8080/video). "
            "Can also be set via the CAMERA_SOURCE environment variable. Default: 0."
        ),
    )
    parser.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Pre-trained YOLOv8 model weights file. Default: {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "-c",
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Minimum confidence threshold (0.0 to 1.0). Default: {DEFAULT_CONFIDENCE}.",
    )
    return parser


def main() -> int:
    """Application entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()

    if not 0.0 < args.conf <= 1.0:
        print(
            "Error: --conf must be greater than 0.0 and less than or equal to 1.0.",
            file=sys.stderr,
        )
        return 1

    try:
        source = parse_camera_source(args.source)
        run_detection(source=source, model_path=args.model, confidence=args.conf)
    except KeyboardInterrupt:
        print("\nDetection stopped by user.")
        return 0
    except (ValueError, ConnectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
