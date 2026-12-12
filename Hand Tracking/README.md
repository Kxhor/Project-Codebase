# Hand Tracking

Real-time 21-point hand landmark tracking, finger counting, and stabilized gesture recognition built with MediaPipe's `HandLandmarker` Tasks API and OpenCV. Supports local webcams, virtual mobile cameras, HTTP/RTSP camera streams, and screen-cast region capture.

## Technologies Used

- Python 3.10+
- MediaPipe (`mediapipe==0.10.32`, `HandLandmarker` Tasks API)
- OpenCV (`opencv-python`)
- NumPy
- Pillow (`ImageGrab` for screen-cast capture)
- Pytest

## Project Structure

```text
Hand Tracking/
├── main.py                         # CLI entry point and real-time OpenCV loop
├── hand_tracking/
│   ├── __init__.py
│   ├── tracker.py                  # MediaPipe HandLandmarker wrapper and model download
│   ├── gesture_recognizer.py       # Finger geometry, 5-gesture mapping, and temporal smoothing
│   ├── video_source.py             # Camera index, IP/RTSP stream, video file, and screen capture
│   └── overlay.py                  # Landmark skeleton and HUD rendering
├── tests/
│   ├── test_gesture_recognizer.py  # Unit tests for finger detection, gestures, and stabilizer
│   └── test_pipeline.py            # Integration tests for tracker, VideoSource, overlay, and CLI
├── pytest.ini
├── requirements.txt
└── README.md
```

## Gesture Mapping

| Gesture | Pattern `(Thumb, Index, Middle, Ring, Pinky)` | Finger Count | Displayed Message |
| :--- | :---: | :---: | :--- |
| Closed Fist | `(0, 0, 0, 0, 0)` | `0` | `Stop` |
| Thumbs Up (pointing upward) | `(1, 0, 0, 0, 0)` | `1` | `Good` |
| Peace / V-Sign | `(0, 1, 1, 0, 0)` | `2` | `Welcome` |
| Three Fingers | `(0, 1, 1, 1, 0)` | `3` | `Nice` |
| Open Palm | `(1, 1, 1, 1, 1)` | `5` | `Hello` |

Unmapped finger combinations (such as 4 raised fingers) still report the finger count while displaying `Message: ---`.

## Prerequisites

- Python 3.10 or higher
- A webcam, virtual camera (DroidCam, Iriun, Camo, Phone Link), Wi-Fi IP/RTSP stream, or screen-cast window
- Internet access on the first run to download `models/hand_landmarker.task` from Google's MediaPipe model storage

## Installation

From the repository root:

```powershell
cd "Hand Tracking"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

List available OpenCV camera indices:

```powershell
python main.py --list-cameras
```

Run with a camera index, Wi-Fi stream, or screen region:

```powershell
# Default camera (index 0)
python main.py --source 0

# Virtual mobile camera without mirror flip
python main.py --source 1 --no-flip

# Wi-Fi IP camera stream
python main.py --source http://192.168.1.25:8080/video

# Screen-cast capture region (x,y,width,height)
python main.py --source screen:0,0,720,1280
```

Optional tuning flags include `--smoothing-window` (default `7`), `--confirm-frames` (default `5`), `--min-detection-confidence` (default `0.6`), `--min-tracking-confidence` (default `0.5`), `--no-display`, and `--max-frames`. Press `q` or `Esc` to exit.

## Expected Output

The OpenCV window displays the live video feed with all 21 hand landmarks, skeleton connections, highlighted raised fingertips, and a top status bar showing the stabilized finger count, mapped gesture message (`Stop`, `Good`, `Welcome`, `Nice`, or `Hello`), and live FPS. When no hand is visible, the HUD displays `Fingers: --` and `No Hand Detected`.

## Testing

Install `pytest` in the virtual environment if not already present and run the full unit and integration test suite:

```powershell
python -m pip install pytest
python -m pytest -v
```

## Troubleshooting

- **Unable to open video source:** Run `python main.py --list-cameras` to check valid device indices, or verify the mobile stream URL is reachable on the same network.
- **Model download failure:** Ensure outbound HTTPS access is available on the first run so `models/hand_landmarker.task` can be saved locally, or pass an existing file with `--model <path>`.
- **Flickering gestures:** Increase `--smoothing-window` or `--confirm-frames` for stricter debouncing, or reduce them for faster transitions.
