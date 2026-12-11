"""Unit tests for finger detection, gesture classification, and temporal stabilization."""

from __future__ import annotations

from dataclasses import dataclass
import math
import pytest

from hand_tracking.gesture_recognizer import (
    GESTURE_MAPPING,
    GestureResult,
    GestureStabilizer,
    classify_gesture,
    detect_fingers,
)


@dataclass
class DummyLandmark:
    x: float
    y: float
    z: float = 0.0


def _build_hand_landmarks(
    thumb_up: bool = False,
    index_up: bool = False,
    middle_up: bool = False,
    ring_up: bool = False,
    pinky_up: bool = False,
    mirror_x: bool = False,
    rotate_deg: float = 0.0,
) -> list[DummyLandmark]:
    """Build anatomically realistic 21 normalized hand landmarks for testing."""
    # Base coordinates in a normalized square frame (wrist at bottom center)
    pts: dict[int, tuple[float, float]] = {
        0: (0.50, 0.80),  # WRIST
        # Thumb base
        1: (0.43, 0.72),  # THUMB_CMC
        2: (0.37, 0.63),  # THUMB_MCP
        # Knuckles (MCPs)
        5: (0.42, 0.56),  # INDEX_MCP
        9: (0.50, 0.54),  # MIDDLE_MCP
        13: (0.58, 0.56),  # RING_MCP
        17: (0.65, 0.60),  # PINKY_MCP
    }

    if thumb_up:
        pts[3] = (0.30, 0.55)  # THUMB_IP
        pts[4] = (0.22, 0.47)  # THUMB_TIP (extended far out)
    else:
        pts[3] = (0.42, 0.59)  # THUMB_IP tucked toward palm
        pts[4] = (0.49, 0.57)  # THUMB_TIP resting across palm/index

    finger_specs = [
        (index_up, 5, 6, 7, 8, -0.02, 0.065),
        (middle_up, 9, 10, 11, 12, 0.00, 0.072),
        (ring_up, 13, 14, 15, 16, 0.01, 0.067),
        (pinky_up, 17, 18, 19, 20, 0.02, 0.055),
    ]

    for is_up, mcp, pip, dip, tip, dx, step in finger_specs:
        mx, my = pts[mcp]
        if is_up:
            pts[pip] = (mx + dx * 0.5, my - step)
            pts[dip] = (mx + dx * 1.0, my - step * 1.95)
            pts[tip] = (mx + dx * 1.3, my - step * 2.85)
        else:
            # Curled downward back toward wrist/palm
            pts[pip] = (mx, my - step * 0.45)
            pts[dip] = (mx, my + step * 0.15)
            pts[tip] = (mx, my + step * 0.55)

    # Apply optional rotation around center (0.5, 0.6)
    rad = math.radians(rotate_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = 0.5, 0.6

    result: list[DummyLandmark] = []
    for idx in range(21):
        x, y = pts[idx]
        if rotate_deg != 0.0:
            rx = cx + (x - cx) * cos_a - (y - cy) * sin_a
            ry = cy + (x - cx) * sin_a + (y - cy) * cos_a
            x, y = rx, ry
        if mirror_x:
            x = 1.0 - x
        result.append(DummyLandmark(x=x, y=y))
    return result


def _build_sideways_thumbs_up(thumbs_down: bool = False) -> list[DummyLandmark]:
    """Build a realistic sideways hand for Thumbs Up (or Thumbs Down)."""
    # Hand rotated 90 degrees: wrist on the left, 4 fingers curled to the right/inward,
    # thumb pointing straight UP (or DOWN when thumbs_down=True).
    sign = 1.0 if thumbs_down else -1.0
    pts: dict[int, tuple[float, float]] = {
        0: (0.30, 0.55),  # WRIST
        1: (0.37, 0.55 + sign * 0.06),  # THUMB_CMC
        2: (0.43, 0.55 + sign * 0.13),  # THUMB_MCP
        3: (0.44, 0.55 + sign * 0.22),  # THUMB_IP
        4: (0.45, 0.55 + sign * 0.31),  # THUMB_TIP
    }
    # 4 curled fingers stacked vertically on the right side of palm
    y_offsets = [0.48, 0.54, 0.60, 0.66]
    for finger_idx, y_base in enumerate(y_offsets):
        mcp = 5 + finger_idx * 4
        pts[mcp] = (0.52, y_base)
        pts[mcp + 1] = (0.60, y_base)
        pts[mcp + 2] = (0.56, y_base + 0.01)
        pts[mcp + 3] = (0.49, y_base + 0.01)

    return [DummyLandmark(x=pts[i][0], y=pts[i][1]) for i in range(21)]


class TestFingerAndGestureDetection:
    @pytest.mark.parametrize(
        "pattern,expected_message",
        [
            ((0, 0, 0, 0, 0), "Stop"),
            ((1, 0, 0, 0, 0), "Good"),
            ((0, 1, 1, 0, 0), "Welcome"),
            ((0, 1, 1, 1, 0), "Nice"),
            ((1, 1, 1, 1, 1), "Hello"),
        ],
    )
    def test_five_required_gestures(
        self,
        pattern: tuple[int, int, int, int, int],
        expected_message: str,
    ) -> None:
        lms = _build_hand_landmarks(*map(bool, pattern))
        result = classify_gesture(lms)
        assert result.hand_detected is True
        assert result.fingers is not None
        assert result.fingers.pattern == pattern
        assert result.finger_count == sum(pattern)
        assert result.message == expected_message

    def test_sideways_thumbs_up_detected_as_good(self) -> None:
        lms = _build_sideways_thumbs_up(thumbs_down=False)
        result = classify_gesture(lms)
        assert result.finger_count == 1
        assert result.fingers is not None
        assert result.fingers.pattern == (1, 0, 0, 0, 0)
        assert result.message == "Good"

    def test_sideways_thumbs_down_not_classified_as_good(self) -> None:
        lms = _build_sideways_thumbs_up(thumbs_down=True)
        result = classify_gesture(lms)
        assert result.finger_count == 1
        assert result.message is None

    @pytest.mark.parametrize("pattern,expected_message", list(GESTURE_MAPPING.items()))
    def test_mirrored_left_and_right_hands(
        self,
        pattern: tuple[int, int, int, int, int],
        expected_message: str,
    ) -> None:
        lms = _build_hand_landmarks(*map(bool, pattern), mirror_x=True)
        result = classify_gesture(lms)
        assert result.finger_count == sum(pattern)
        assert result.message == expected_message

    @pytest.mark.parametrize("angle", [-25.0, 20.0])
    def test_tilted_hand_invariance(self, angle: float) -> None:
        lms = _build_hand_landmarks(index_up=True, middle_up=True, rotate_deg=angle)
        result = classify_gesture(lms)
        assert result.finger_count == 2
        assert result.message == "Welcome"

    @pytest.mark.parametrize("frame_shape", [(720, 1280), (1280, 720)])
    def test_aspect_ratio_correction_landscape_and_portrait(
        self,
        frame_shape: tuple[int, int],
    ) -> None:
        # Scale normalized coordinates inversely by frame dimensions so physical hand proportions remain square
        height, width = frame_shape
        base = _build_hand_landmarks(
            thumb_up=True, index_up=True, middle_up=True, ring_up=True, pinky_up=True
        )
        scale = min(width, height)
        adjusted = [
            DummyLandmark(
                x=0.5 + (lm.x - 0.5) * (scale / width),
                y=0.5 + (lm.y - 0.5) * (scale / height),
            )
            for lm in base
        ]
        result = classify_gesture(adjusted, frame_shape=frame_shape)
        assert result.finger_count == 5
        assert result.message == "Hello"

    def test_unmapped_finger_combinations_count_accurately_without_message(self) -> None:
        # Four fingers raised (not one of the 5 mapped gestures)
        four_fingers = _build_hand_landmarks(
            index_up=True, middle_up=True, ring_up=True, pinky_up=True
        )
        res4 = classify_gesture(four_fingers)
        assert res4.finger_count == 4
        assert res4.message is None

        # Index finger only
        index_only = _build_hand_landmarks(index_up=True)
        res1 = classify_gesture(index_only)
        assert res1.finger_count == 1
        assert res1.message is None

    def test_invalid_landmark_count_raises(self) -> None:
        with pytest.raises(ValueError, match="Expected 21 hand landmarks"):
            detect_fingers([DummyLandmark(0.5, 0.5)] * 10)


class TestGestureStabilizer:
    def test_prevents_flicker_on_brief_noise(self) -> None:
        stabilizer = GestureStabilizer(window_size=7, min_confirm_frames=5)

        hello = GestureResult(hand_detected=True, finger_count=5, message="Hello")
        stop = GestureResult(hand_detected=True, finger_count=0, message="Stop")

        # Establish stable "Hello"
        out = None
        for _ in range(5):
            out = stabilizer.update(hello)
        assert out is not None
        assert out.message == "Hello"
        assert out.finger_count == 5

        # Two noisy frames of "Stop" must NOT switch the displayed message
        for _ in range(2):
            out = stabilizer.update(stop)
        assert out.message == "Hello"

        # Sustaining "Stop" switches cleanly once confirmed
        for _ in range(4):
            out = stabilizer.update(stop)
        assert out.message == "Stop"
        assert out.finger_count == 0

    def test_handles_no_hand_grace_period_and_reset(self) -> None:
        stabilizer = GestureStabilizer(
            window_size=5,
            min_confirm_frames=3,
            no_hand_grace_frames=4,
        )
        welcome = GestureResult(hand_detected=True, finger_count=2, message="Welcome")

        for _ in range(3):
            out = stabilizer.update(welcome)
        assert out.hand_detected is True
        assert out.message == "Welcome"

        # 2 dropped frames stay within grace period (no flicker)
        for _ in range(2):
            out = stabilizer.update(None)
        assert out.hand_detected is True
        assert out.message == "Welcome"

        # Continuing absence clears cleanly to No Hand Detected
        for _ in range(2):
            out = stabilizer.update(None)
        assert out.hand_detected is False
        assert out.finger_count == 0
        assert out.message is None
