"""Finger counting, gesture classification, and temporal smoothing.

Gesture Mapping (Thumb, Index, Middle, Ring, Pinky):
    - (0, 0, 0, 0, 0) [0 fingers, Closed Fist]               -> "Stop"
    - (1, 0, 0, 0, 0) [1 finger, Thumbs Up]                  -> "Good"
    - (0, 1, 1, 0, 0) [2 fingers, Peace / Index + Middle]    -> "Welcome"
    - (0, 1, 1, 1, 0) [3 fingers, Index + Middle + Ring]     -> "Nice"
    - (1, 1, 1, 1, 1) [5 fingers, Open Palm]                 -> "Hello"
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from typing import Protocol, Sequence


# MediaPipe Hand Landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

NON_THUMB_FINGERS = (
    ("index", INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    ("middle", MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    ("ring", RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    ("pinky", PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

GESTURE_MAPPING: dict[tuple[int, int, int, int, int], str] = {
    (0, 0, 0, 0, 0): "Stop",
    (1, 0, 0, 0, 0): "Good",
    (0, 1, 1, 0, 0): "Welcome",
    (0, 1, 1, 1, 0): "Nice",
    (1, 1, 1, 1, 1): "Hello",
}


class LandmarkLike(Protocol):
    """Minimal protocol matching MediaPipe NormalizedLandmark objects."""

    x: float
    y: float


@dataclass(frozen=True)
class FingerState:
    """Raised state for each finger on a detected hand."""

    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def pattern(self) -> tuple[int, int, int, int, int]:
        """Return binary (Thumb, Index, Middle, Ring, Pinky) tuple."""
        return (
            int(self.thumb),
            int(self.index),
            int(self.middle),
            int(self.ring),
            int(self.pinky),
        )

    @property
    def count(self) -> int:
        """Return total number of raised fingers (0-5)."""
        return sum(self.pattern)


@dataclass(frozen=True)
class GestureResult:
    """Current frame or stabilized hand gesture recognition result."""

    hand_detected: bool
    finger_count: int
    message: str | None
    fingers: FingerState | None = None


def _to_2d_points(
    landmarks: Sequence[LandmarkLike],
    frame_shape: tuple[int, int] | None = None,
) -> list[tuple[float, float]]:
    """Convert normalized landmarks to aspect-ratio-corrected 2D coordinates."""
    if len(landmarks) < 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(landmarks)}")

    if frame_shape is not None:
        height, width = frame_shape
        scale_x = float(width)
        scale_y = float(height)
    else:
        scale_x = 1.0
        scale_y = 1.0

    return [(lm.x * scale_x, lm.y * scale_y) for lm in landmarks[:21]]


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_degrees(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    """Compute angle ABC in degrees in range [0, 180]."""
    v1x, v1y = a[0] - b[0], a[1] - b[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    mag1 = math.hypot(v1x, v1y)
    mag2 = math.hypot(v2x, v2y)
    if mag1 < 1e-9 or mag2 < 1e-9:
        return 0.0
    cos_theta = (v1x * v2x + v1y * v2y) / (mag1 * mag2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def _is_non_thumb_raised(
    pts: list[tuple[float, float]],
    mcp_idx: int,
    pip_idx: int,
    dip_idx: int,
    tip_idx: int,
) -> bool:
    """Determine if a non-thumb finger is extended using rotation-invariant geometry."""
    wrist = pts[WRIST]
    mcp = pts[mcp_idx]
    pip = pts[pip_idx]
    dip = pts[dip_idx]
    tip = pts[tip_idx]

    dist_tip_wrist = _distance(wrist, tip)
    dist_pip_wrist = _distance(wrist, pip)
    dist_mcp_wrist = _distance(wrist, mcp)

    # Distance check: extended fingertip is significantly farther from wrist than PIP and MCP
    far_from_wrist = (
        dist_tip_wrist > dist_pip_wrist * 1.06
        and dist_tip_wrist > dist_mcp_wrist * 1.20
    )

    # Straightness check: PIP and DIP joints are open (not curled inward)
    pip_angle = _angle_degrees(mcp, pip, dip)
    dip_angle = _angle_degrees(pip, dip, tip)
    overall_angle = _angle_degrees(mcp, pip, tip)

    straight_enough = (
        pip_angle >= 140.0
        and dip_angle >= 135.0
        and overall_angle >= 145.0
    )

    return far_from_wrist and straight_enough


def _is_thumb_raised(pts: list[tuple[float, float]]) -> bool:
    """Determine if the thumb is extended away from the palm (rotation & handedness invariant)."""
    wrist = pts[WRIST]
    cmc = pts[THUMB_CMC]
    mcp = pts[THUMB_MCP]
    ip = pts[THUMB_IP]
    tip = pts[THUMB_TIP]
    index_mcp = pts[INDEX_MCP]
    middle_mcp = pts[MIDDLE_MCP]
    pinky_mcp = pts[PINKY_MCP]

    palm_size = _distance(wrist, middle_mcp)
    if palm_size < 1e-6:
        return False

    # Joint straightness
    mcp_angle = _angle_degrees(cmc, mcp, tip)
    ip_angle = _angle_degrees(mcp, ip, tip)
    straight_enough = mcp_angle >= 135.0 and ip_angle >= 140.0

    # Thumb tip extended further outward than IP joint from both wrist and pinky side of palm
    extended_from_wrist = _distance(wrist, tip) > _distance(wrist, ip) * 1.03
    extended_from_pinky = _distance(pinky_mcp, tip) > _distance(pinky_mcp, ip) * 1.02

    # Thumb tip clearly separated from index and middle knuckles (not tucked across palm/fist)
    separated_from_index = _distance(tip, index_mcp) > 0.42 * palm_size
    separated_from_middle = _distance(tip, middle_mcp) > 0.55 * palm_size

    return (
        straight_enough
        and extended_from_wrist
        and extended_from_pinky
        and separated_from_index
        and separated_from_middle
    )


def detect_fingers(
    landmarks: Sequence[LandmarkLike],
    frame_shape: tuple[int, int] | None = None,
) -> FingerState:
    """Compute raised state for all five fingers from 21 MediaPipe hand landmarks.

    Args:
        landmarks: Sequence of 21 normalized hand landmarks.
        frame_shape: Optional (height, width) tuple for aspect-ratio correction.

    Returns:
        FingerState indicating which fingers are raised.
    """
    pts = _to_2d_points(landmarks, frame_shape=frame_shape)

    thumb = _is_thumb_raised(pts)
    index = _is_non_thumb_raised(pts, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    middle = _is_non_thumb_raised(pts, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    ring = _is_non_thumb_raised(pts, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    pinky = _is_non_thumb_raised(pts, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

    return FingerState(
        thumb=thumb,
        index=index,
        middle=middle,
        ring=ring,
        pinky=pinky,
    )


def classify_gesture(
    landmarks: Sequence[LandmarkLike],
    frame_shape: tuple[int, int] | None = None,
) -> GestureResult:
    """Detect raised fingers and map the hand pose to one of the five messages.

    Messages:
        - "Stop"    : Closed fist (0 fingers)
        - "Good"    : Thumbs up (1 finger: thumb raised and pointing upward)
        - "Welcome" : Peace / V-sign (2 fingers: index + middle)
        - "Nice"    : Three fingers (3 fingers: index + middle + ring)
        - "Hello"   : Open palm (5 fingers)
    """
    fingers = detect_fingers(landmarks, frame_shape=frame_shape)
    pattern = fingers.pattern
    message = GESTURE_MAPPING.get(pattern)

    # For "Good" (Thumbs Up), verify the thumb points generally upward (smaller y in image coords)
    if pattern == (1, 0, 0, 0, 0):
        if landmarks[THUMB_TIP].y >= landmarks[THUMB_MCP].y:
            message = None

    return GestureResult(
        hand_detected=True,
        finger_count=fingers.count,
        message=message,
        fingers=fingers,
    )


class GestureStabilizer:
    """Temporal smoothing and debouncing to prevent message flickering.

    Requires consistent detections across multiple recent frames before switching
    the displayed gesture message, and tolerates brief single-frame tracking drops.
    """

    def __init__(
        self,
        window_size: int = 7,
        min_confirm_frames: int = 5,
        finger_window_size: int = 5,
        no_hand_grace_frames: int = 5,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not (1 <= min_confirm_frames <= window_size):
            raise ValueError("min_confirm_frames must be between 1 and window_size")
        if finger_window_size < 1:
            raise ValueError("finger_window_size must be >= 1")
        if no_hand_grace_frames < 1:
            raise ValueError("no_hand_grace_frames must be >= 1")

        self.window_size = window_size
        self.min_confirm_frames = min_confirm_frames
        self.finger_window_size = finger_window_size
        self.no_hand_grace_frames = no_hand_grace_frames

        self._message_history: deque[str | None] = deque(maxlen=window_size)
        self._finger_history: deque[int] = deque(maxlen=finger_window_size)
        self._stable_message: str | None = None
        self._stable_finger_count: int = 0
        self._stable_fingers: FingerState | None = None
        self._missing_frames: int = 0
        self._has_hand: bool = False

    def reset(self) -> None:
        """Clear all temporal state."""
        self._message_history.clear()
        self._finger_history.clear()
        self._stable_message = None
        self._stable_finger_count = 0
        self._stable_fingers = None
        self._missing_frames = 0
        self._has_hand = False

    def update(self, raw_result: GestureResult | None) -> GestureResult:
        """Ingest a per-frame GestureResult (or None if no hand was found) and return stabilized output."""
        if raw_result is None or not raw_result.hand_detected:
            self._missing_frames += 1
            if not self._has_hand or self._missing_frames >= self.no_hand_grace_frames:
                self.reset()
                return GestureResult(
                    hand_detected=False,
                    finger_count=0,
                    message=None,
                    fingers=None,
                )
            # Within grace period: hold previous stable output to absorb 1-frame dropouts
            return GestureResult(
                hand_detected=True,
                finger_count=self._stable_finger_count,
                message=self._stable_message,
                fingers=self._stable_fingers,
            )

        # Hand is visible
        self._missing_frames = 0
        self._has_hand = True
        self._stable_fingers = raw_result.fingers

        # Stabilize finger count via rolling mode (ties broken by latest value)
        self._finger_history.append(raw_result.finger_count)
        finger_counts = Counter(self._finger_history)
        max_freq = max(finger_counts.values())
        if finger_counts[raw_result.finger_count] == max_freq:
            self._stable_finger_count = raw_result.finger_count
        else:
            self._stable_finger_count = finger_counts.most_common(1)[0][0]

        # Stabilize gesture message with confirmation threshold
        self._message_history.append(raw_result.message)
        msg_counts = Counter(self._message_history)
        candidate, candidate_freq = msg_counts.most_common(1)[0]
        if candidate_freq >= self.min_confirm_frames:
            self._stable_message = candidate

        return GestureResult(
            hand_detected=True,
            finger_count=self._stable_finger_count,
            message=self._stable_message,
            fingers=self._stable_fingers,
        )
