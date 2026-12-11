"""OpenCV drawing helpers for hand landmarks, finger count, and gesture messages."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from hand_tracking.gesture_recognizer import (
    INDEX_TIP,
    MIDDLE_TIP,
    PINKY_TIP,
    RING_TIP,
    THUMB_TIP,
    GestureResult,
)
from hand_tracking.tracker import HAND_CONNECTIONS, HandDetection


FINGERTIP_INDICES = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

# High-contrast BGR colors per gesture message
MESSAGE_COLORS: dict[str, tuple[int, int, int]] = {
    "Hello": (80, 220, 100),    # Green
    "Welcome": (235, 190, 60),  # Cyan-blue
    "Good": (60, 200, 255),     # Amber
    "Nice": (220, 140, 255),    # Lavender-pink
    "Stop": (70, 80, 245),      # Red
}


def draw_hand_landmarks(
    frame: np.ndarray,
    detections: Sequence[HandDetection],
    gesture: GestureResult | None = None,
) -> np.ndarray:
    """Draw hand skeleton connections and all 21 landmarks onto the BGR frame in place."""
    height, width = frame.shape[:2]

    raised_tip_indices: set[int] = set()
    if gesture is not None and gesture.fingers is not None:
        for is_up, tip_idx in zip(gesture.fingers.pattern, FINGERTIP_INDICES):
            if is_up:
                raised_tip_indices.add(tip_idx)

    for detection in detections:
        landmarks = detection.landmarks
        if len(landmarks) < 21:
            continue

        pixel_points: list[tuple[int, int]] = [
            (
                int(min(max(lm.x, 0.0), 1.0) * (width - 1)),
                int(min(max(lm.y, 0.0), 1.0) * (height - 1)),
            )
            for lm in landmarks[:21]
        ]

        # Draw connections (hand skeleton)
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(pixel_points) and end_idx < len(pixel_points):
                cv2.line(
                    frame,
                    pixel_points[start_idx],
                    pixel_points[end_idx],
                    (230, 230, 230),
                    2,
                    cv2.LINE_AA,
                )

        # Draw all 21 landmarks, emphasizing raised fingertips
        for idx, pt in enumerate(pixel_points):
            if idx in raised_tip_indices:
                cv2.circle(frame, pt, 8, (0, 255, 120), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 8, (20, 40, 20), 2, cv2.LINE_AA)
            elif idx in FINGERTIP_INDICES:
                cv2.circle(frame, pt, 6, (255, 180, 50), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 6, (30, 30, 30), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, pt, 4, (50, 140, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, pt, 4, (20, 20, 20), 1, cv2.LINE_AA)

    return frame


def draw_hud(
    frame: np.ndarray,
    gesture: GestureResult,
    fps: float | None = None,
) -> np.ndarray:
    """Draw a minimal status overlay displaying finger count and gesture message."""
    height, width = frame.shape[:2]
    bar_height = min(96, max(72, int(height * 0.14)))

    # Translucent dark header strip for crisp readability over any camera background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, bar_height), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, dst=frame)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(0.95, width / 950.0))
    thickness = 2 if scale >= 0.7 else 1

    if gesture.hand_detected:
        finger_text = f"Fingers: {gesture.finger_count}"
        if gesture.message is not None:
            message_text = f"Message: {gesture.message}"
            message_color = MESSAGE_COLORS.get(gesture.message, (255, 255, 255))
        else:
            message_text = "Message: ---"
            message_color = (180, 180, 185)
    else:
        finger_text = "Fingers: --"
        message_text = "No Hand Detected"
        message_color = (160, 165, 175)

    line1_y = int(bar_height * 0.42)
    line2_y = int(bar_height * 0.84)

    cv2.putText(
        frame,
        finger_text,
        (18, line1_y),
        font,
        scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        message_text,
        (18, line2_y),
        font,
        scale * 1.1,
        message_color,
        thickness + 1,
        cv2.LINE_AA,
    )

    # Right-aligned FPS and exit hint
    right_scale = max(0.45, scale * 0.62)
    if fps is not None and fps > 0:
        fps_text = f"FPS: {fps:.1f}"
        (tw, _), _ = cv2.getTextSize(fps_text, font, right_scale, 1)
        cv2.putText(
            frame,
            fps_text,
            (max(18, width - tw - 18), line1_y),
            font,
            right_scale,
            (190, 195, 200),
            1,
            cv2.LINE_AA,
        )

    hint_text = "Press Q or ESC to quit"
    (hw, _), _ = cv2.getTextSize(hint_text, font, right_scale, 1)
    cv2.putText(
        frame,
        hint_text,
        (max(18, width - hw - 18), line2_y),
        font,
        right_scale,
        (150, 155, 160),
        1,
        cv2.LINE_AA,
    )

    return frame
