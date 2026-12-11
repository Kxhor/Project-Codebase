"""MediaPipe HandLandmarker wrapper for real-time hand tracking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
import numpy as np


DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    (conn.start, conn.end)
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS
)


@dataclass(frozen=True)
class HandDetection:
    """Single detected hand with its 21 normalized landmarks and handedness."""

    landmarks: list[Any]
    handedness: str
    confidence: float


def ensure_model_file(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
) -> Path:
    """Ensure the MediaPipe hand_landmarker.task model exists locally, downloading if needed."""
    path = Path(model_path)
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".task.tmp")
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


class HandTracker:
    """Real-time hand detector and landmark tracker backed by MediaPipe Tasks API."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.6,
        min_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        running_mode: vision.RunningMode = vision.RunningMode.VIDEO,
    ) -> None:
        resolved_model = ensure_model_file(model_path).resolve()

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._running_mode = running_mode
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def __enter__(self) -> HandTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(
        self,
        bgr_frame: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> list[HandDetection]:
        """Run hand landmark detection on a BGR OpenCV frame.

        Args:
            bgr_frame: HxWx3 uint8 numpy array in BGR color order.
            timestamp_ms: Optional monotonically increasing frame timestamp (VIDEO mode).

        Returns:
            List of HandDetection objects (empty if no hand is visible).
        """
        if self._landmarker is None:
            raise RuntimeError("HandTracker has already been closed.")
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if self._running_mode == vision.RunningMode.VIDEO:
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)

        detections: list[HandDetection] = []
        if not result.hand_landmarks:
            return detections

        for idx, hand_lms in enumerate(result.hand_landmarks):
            handedness_label = "Unknown"
            confidence = 1.0
            if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                category = result.handedness[idx][0]
                handedness_label = category.category_name or category.display_name or "Unknown"
                confidence = float(category.score)

            detections.append(
                HandDetection(
                    landmarks=list(hand_lms),
                    handedness=handedness_label,
                    confidence=confidence,
                )
            )

        return detections
