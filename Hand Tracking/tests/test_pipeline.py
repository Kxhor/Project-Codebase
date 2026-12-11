"""Integration tests for MediaPipe HandTracker, VideoSource, overlay, and CLI pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
from mediapipe.tasks.python import vision
import numpy as np
import pytest

from hand_tracking.gesture_recognizer import FingerState, GestureResult
from hand_tracking.overlay import draw_hand_landmarks, draw_hud
from hand_tracking.tracker import DEFAULT_MODEL_PATH, HandDetection, HandTracker
from hand_tracking.video_source import (
    ScreenRegion,
    VideoSource,
    parse_capture_source,
    parse_screen_region,
)
from main import main


@dataclass
class DummyLandmark:
    x: float
    y: float


def _write_synthetic_video(path: Path, num_frames: int = 12) -> Path:
    """Create a small synthetic AVI video using OpenCV for headless pipeline tests."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (320, 240))
    assert writer.isOpened(), "Failed to create synthetic test video"
    try:
        for i in range(num_frames):
            frame = np.full((240, 320, 3), fill_value=(25 + i * 3, 40, 55), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


class TestVideoSourceParsing:
    def test_parse_capture_source(self) -> None:
        assert parse_capture_source("0") == 0
        assert parse_capture_source("2") == 2
        assert parse_capture_source(1) == 1
        assert parse_capture_source("http://192.168.1.10:8080/video") == "http://192.168.1.10:8080/video"
        assert parse_capture_source("rtsp://192.168.1.10:554/stream") == "rtsp://192.168.1.10:554/stream"

    def test_parse_screen_region(self) -> None:
        assert parse_screen_region("screen") is None
        assert parse_screen_region("SCREEN:10,20,640,480") == ScreenRegion(
            x=10, y=20, width=640, height=480
        )
        assert ScreenRegion(10, 20, 640, 480).bbox == (10, 20, 650, 500)

    @pytest.mark.parametrize("bad_spec", ["screen:1,2,3", "screen:a,b,c,d", "screen:0,0,-10,100"])
    def test_parse_screen_region_invalid(self, bad_spec: str) -> None:
        with pytest.raises(ValueError):
            parse_screen_region(bad_spec)

    def test_video_source_reads_video_file(self, tmp_path: Path) -> None:
        video_path = _write_synthetic_video(tmp_path / "sample.avi", num_frames=5)
        with VideoSource(source=str(video_path)) as vs:
            frames = 0
            while True:
                ok, frame = vs.read()
                if not ok:
                    break
                assert frame is not None
                assert frame.shape == (240, 320, 3)
                frames += 1
        assert frames == 5

    def test_video_source_invalid_path_raises(self) -> None:
        with pytest.raises(RuntimeError, match="Unable to open video source"):
            VideoSource(source="nonexistent_file_12345.mp4")


class TestOverlay:
    def test_draw_landmarks_and_hud_modifies_frame(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        landmarks = [DummyLandmark(x=0.3 + i * 0.02, y=0.5) for i in range(21)]
        detection = HandDetection(landmarks=landmarks, handedness="Right", confidence=0.95)
        gesture = GestureResult(
            hand_detected=True,
            finger_count=5,
            message="Hello",
            fingers=FingerState(True, True, True, True, True),
        )

        draw_hand_landmarks(frame, [detection], gesture=gesture)
        draw_hud(frame, gesture, fps=30.0)
        assert int(frame.sum()) > 0

    def test_draw_hud_no_hand_visible(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        no_hand = GestureResult(hand_detected=False, finger_count=0, message=None)
        draw_hud(frame, no_hand, fps=28.5)
        assert int(frame.sum()) > 0


class TestMediaPipeTrackerIntegration:
    def test_hand_tracker_no_hand_in_video_and_image_mode(self) -> None:
        assert DEFAULT_MODEL_PATH.is_file(), "MediaPipe hand_landmarker.task model must exist"
        blank = np.zeros((480, 640, 3), dtype=np.uint8)

        with HandTracker(running_mode=vision.RunningMode.VIDEO) as tracker:
            # Repeated timestamps must be handled monotonically without error
            assert tracker.detect(blank, timestamp_ms=100) == []
            assert tracker.detect(blank, timestamp_ms=100) == []

        with HandTracker(running_mode=vision.RunningMode.IMAGE) as image_tracker:
            assert image_tracker.detect(blank) == []

    def test_end_to_end_cli_headless(self, tmp_path: Path) -> None:
        video_path = _write_synthetic_video(tmp_path / "e2e.avi", num_frames=8)
        exit_code = main(
            [
                "--source",
                str(video_path),
                "--no-display",
                "--max-frames",
                "8",
            ]
        )
        assert exit_code == 0
