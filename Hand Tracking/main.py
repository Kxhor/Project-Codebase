"""Real-Time Hand Tracking and Gesture Recognition Using MediaPipe.

Run directly with a virtual mobile camera, Wi-Fi IP stream, or screen-cast region:
    python main.py                                    # Default camera (index 0)
    python main.py --source 1                         # Virtual mobile camera (e.g., DroidCam / Iriun)
    python main.py --source http://192.168.1.5:8080/video  # Mobile IP Webcam stream
    python main.py --source screen:0,0,720,1280       # Screen-cast region (e.g., scrcpy / Phone Link)
    python main.py --list-cameras                     # List available camera indices
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Sequence

import cv2

from hand_tracking.gesture_recognizer import GestureStabilizer, classify_gesture
from hand_tracking.overlay import draw_hand_landmarks, draw_hud
from hand_tracking.tracker import DEFAULT_MODEL_PATH, HandTracker
from hand_tracking.video_source import VideoSource, list_available_cameras


WINDOW_NAME = "Real-Time Hand Tracking & Gesture Recognition"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-Time Hand Tracking and Gesture Recognition Using MediaPipe"
    )
    parser.add_argument(
        "--source",
        default="0",
        help=(
            "Video source: camera index ('0', '1'), mobile stream URL "
            "('http://<ip>:8080/video', 'rtsp://...'), screen-cast capture "
            "('screen' or 'screen:x,y,w,h'), or path to a video file."
        ),
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List available OpenCV camera indices and exit.",
    )
    parser.add_argument(
        "--flip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Horizontally mirror the camera feed (--flip / --no-flip). "
            "Defaults to mirrored for camera indices and unflipped for screen-cast/video files."
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested capture width for camera index sources (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested capture height for camera index sources (default: 720).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to MediaPipe hand_landmarker.task model file.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=0.6,
        help="Minimum hand detection confidence threshold (default: 0.6).",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=0.5,
        help="Minimum hand tracking confidence threshold (default: 0.5).",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=7,
        help="Rolling window size for gesture stabilization (default: 7).",
    )
    parser.add_argument(
        "--confirm-frames",
        type=int,
        default=5,
        help="Frames required in window to switch displayed message (default: 5).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop automatically after processing N frames (0 = run continuously).",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Process frames without opening an OpenCV window (useful for headless testing).",
    )
    return parser


def _should_flip(source: str, flip_flag: bool | None) -> bool:
    if flip_flag is not None:
        return flip_flag
    # Mirror camera indices by default; keep screen-cast and URL/file feeds unmirrored
    return source.strip().isdigit()


def run_app(args: argparse.Namespace) -> int:
    if args.list_cameras:
        cameras = list_available_cameras()
        if not cameras:
            print("No OpenCV cameras detected.")
        else:
            print("Available OpenCV cameras:")
            for idx, w, h in cameras:
                print(f"  --source {idx}  ({w}x{h})")
        return 0

    flip_frame = _should_flip(args.source, args.flip)

    stabilizer = GestureStabilizer(
        window_size=args.smoothing_window,
        min_confirm_frames=args.confirm_frames,
    )

    try:
        video = VideoSource(
            source=args.source,
            width=args.width,
            height=args.height,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Connected to source: {video.description}")
    print("Gesture mapping: Fist=Stop | Thumbs Up=Good | 2 Fingers=Welcome | 3 Fingers=Nice | 5 Fingers=Hello")
    if not args.no_display:
        print("Press 'q' or 'ESC' in the camera window to exit.")

    frame_count = 0
    fps = 0.0
    prev_time = time.perf_counter()

    try:
        with video, HandTracker(
            model_path=args.model,
            max_num_hands=1,
            min_detection_confidence=args.min_detection_confidence,
            min_tracking_confidence=args.min_tracking_confidence,
        ) as tracker:
            while True:
                ok, frame = video.read()
                if not ok or frame is None:
                    print("Video feed ended or disconnected.")
                    break

                if flip_frame:
                    frame = cv2.flip(frame, 1)

                timestamp_ms = int(time.monotonic() * 1000)
                detections = tracker.detect(frame, timestamp_ms=timestamp_ms)

                if detections:
                    raw_gesture = classify_gesture(
                        detections[0].landmarks,
                        frame_shape=frame.shape[:2],
                    )
                else:
                    raw_gesture = None

                stable_gesture = stabilizer.update(raw_gesture)

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps = instant_fps if fps == 0.0 else (0.85 * fps + 0.15 * instant_fps)

                draw_hand_landmarks(frame, detections, gesture=stable_gesture)
                draw_hud(frame, stable_gesture, fps=fps)

                frame_count += 1
                if not args.no_display:
                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):  # q or ESC
                        break
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break

                if args.max_frames > 0 and frame_count >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_app(args)


if __name__ == "__main__":
    raise SystemExit(main())
