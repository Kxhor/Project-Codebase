"""Video capture abstraction supporting mobile cameras and screen casting.

Supported source specifications:
    - Integer camera index (e.g. "0", "1"): virtual cameras from DroidCam,
      Iriun Webcam, Camo, EpocCam, Windows Phone Link, or local webcams.
    - Stream URL (e.g. "http://192.168.1.10:8080/video", "rtsp://..."):
      Wi-Fi mobile camera streams from IP Webcam, DroidCam HTTP, etc.
    - Screen capture ("screen" or "screen:x,y,w,h"): captures a live
      screen-cast window/region (e.g. scrcpy, LetsView, Vysor, Miracast).
    - Local video file path (e.g. "sample.mp4"): useful for offline testing.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class ScreenRegion:
    """Screen capture bounding box in pixels."""

    x: int
    y: int
    width: int
    height: int

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


def parse_screen_region(source: str) -> ScreenRegion | None:
    """Parse 'screen' (full screen -> None) or 'screen:x,y,w,h' into ScreenRegion."""
    normalized = source.strip().lower()
    if normalized == "screen":
        return None
    if not normalized.startswith("screen:"):
        raise ValueError(f"Invalid screen source specification: {source!r}")

    parts = normalized.split(":", 1)[1].split(",")
    if len(parts) != 4:
        raise ValueError(
            "Screen region must have 4 comma-separated integers: 'screen:x,y,w,h'"
        )
    try:
        x, y, width, height = (int(p.strip()) for p in parts)
    except ValueError as exc:
        raise ValueError(
            f"Screen region coordinates must be integers, got: {source!r}"
        ) from exc

    if width <= 0 or height <= 0:
        raise ValueError("Screen region width and height must be positive integers.")
    return ScreenRegion(x=x, y=y, width=width, height=height)


def parse_capture_source(source: str | int) -> int | str:
    """Convert numeric string sources like '0' to int while keeping URLs/paths as str."""
    if isinstance(source, int):
        return source
    stripped = source.strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def list_available_cameras(max_index: int = 6) -> list[tuple[int, int, int]]:
    """Probe OpenCV camera indices and return list of (index, width, height)."""
    available: list[tuple[int, int, int]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                available.append((idx, w, h))
        cap.release()
    return available


class VideoSource:
    """Unified frame reader for mobile camera streams, virtual cameras, and screen casting."""

    def __init__(
        self,
        source: str | int = 0,
        width: int | None = 1280,
        height: int | None = 720,
        reconnect_attempts: int = 3,
        reconnect_delay_s: float = 1.0,
    ) -> None:
        self._raw_source = source
        self._width = width
        self._height = height
        self._reconnect_attempts = max(0, reconnect_attempts)
        self._reconnect_delay_s = max(0.1, reconnect_delay_s)

        self._is_screen = isinstance(source, str) and (
            source.strip().lower() == "screen"
            or source.strip().lower().startswith("screen:")
        )
        self._screen_region: ScreenRegion | None = None
        self._image_grab: Any = None
        self._cap: cv2.VideoCapture | None = None
        self._parsed_source: int | str | None = None
        self._is_network_stream = False

        if self._is_screen:
            assert isinstance(source, str)
            self._screen_region = parse_screen_region(source)
            from PIL import ImageGrab

            self._image_grab = ImageGrab
        else:
            self._parsed_source = parse_capture_source(source)
            self._is_network_stream = isinstance(self._parsed_source, str) and (
                self._parsed_source.startswith(("http://", "https://", "rtsp://", "rtmp://"))
            )
            self._open_capture()

    def _open_capture(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

        assert self._parsed_source is not None
        cap = cv2.VideoCapture(self._parsed_source)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"Unable to open video source {self._raw_source!r}. "
                "Verify your mobile camera app or screen-casting connection is active."
            )

        # Keep latency low for live camera/IP streams
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if isinstance(self._parsed_source, int):
            if self._width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            if self._height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)

        self._cap = cap

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    @property
    def description(self) -> str:
        """Human-readable label describing the active video source."""
        if self._is_screen:
            if self._screen_region is None:
                return "Screen Cast (Full Screen)"
            r = self._screen_region
            return f"Screen Cast ({r.x},{r.y} {r.width}x{r.height})"
        if isinstance(self._parsed_source, int):
            return f"Camera Index {self._parsed_source}"
        return str(self._parsed_source)

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read the next BGR frame from the active source."""
        if self._is_screen:
            bbox = self._screen_region.bbox if self._screen_region is not None else None
            pil_img = self._image_grab.grab(bbox=bbox)
            if pil_img is None:
                return False, None
            rgb_frame = np.asarray(pil_img)
            if rgb_frame.ndim != 3 or rgb_frame.shape[2] < 3:
                return False, None
            bgr_frame = cv2.cvtColor(rgb_frame[:, :, :3], cv2.COLOR_RGB2BGR)
            return True, bgr_frame

        if self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if ok and frame is not None:
            return True, frame

        # Attempt brief reconnect for flaky Wi-Fi mobile streams
        if self._is_network_stream and self._reconnect_attempts > 0:
            for _ in range(self._reconnect_attempts):
                time.sleep(self._reconnect_delay_s)
                try:
                    self._open_capture()
                except RuntimeError:
                    continue
                if self._cap is not None:
                    ok, frame = self._cap.read()
                    if ok and frame is not None:
                        return True, frame

        return False, None

    def release(self) -> None:
        """Release camera or stream resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
