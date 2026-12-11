# Real-Time Hand Tracking and Gesture Recognition Using MediaPipe

A real-time computer vision application built with **Python**, **MediaPipe**, and **OpenCV** that tracks a user's hand from a mobile camera (via virtual camera casting, Wi-Fi IP streaming, or screen casting), renders all 21 hand landmarks, counts raised fingers accurately, and displays stabilized interactive messages on the live camera window.

---

## Features

- **Real-time hand detection & landmark tracking** using MediaPipe's `HandLandmarker` Tasks API (`VIDEO` mode).
- **Rotation- and handedness-invariant finger counting** using aspect-ratio-corrected joint angles and wrist/palm distances (works reliably for left/right hands, portrait/landscape mobile feeds, and sideways poses such as Thumbs Up).
- **Five distinct hand gestures** mapped to interactive messages (`Hello`, `Welcome`, `Good`, `Nice`, `Stop`).
- **Temporal stabilization (debouncing)** using a rolling confirmation window to prevent flickering or rapid message switching, plus a short grace period for transient 1-frame dropouts.
- **Graceful no-hand handling** displaying `Fingers: --` and `No Hand Detected` when no hand is in view.
- **Flexible mobile camera & screen-casting input** supporting virtual webcams, Wi-Fi IP/RTSP streams, and live screen-cast region capture.

---

## Gesture Mapping

| Gesture | Raised Finger Pattern `(T, I, M, R, P)` | Finger Count | Displayed Message |
| :--- | :---: | :---: | :--- |
| **Closed Fist** (all fingers curled) | `(0, 0, 0, 0, 0)` | `0` | **Stop** |
| **Thumbs Up** (thumb raised upward only) | `(1, 0, 0, 0, 0)` | `1` | **Good** |
| **Peace / V-Sign** (index + middle raised) | `(0, 1, 1, 0, 0)` | `2` | **Welcome** |
| **Three Fingers** (index + middle + ring raised) | `(0, 1, 1, 1, 0)` | `3` | **Nice** |
| **Open Palm** (all five fingers raised) | `(1, 1, 1, 1, 1)` | `5` | **Hello** |

> For any hand pose outside the five mapped gestures (for example, 4 fingers raised), the live window still displays the accurate finger count while showing `Message: ---`.

---

## Project Structure

```text
Hand Tracking/
├── main.py                         # CLI entry point & real-time OpenCV loop
├── hand_tracking/
│   ├── __init__.py
│   ├── tracker.py                  # MediaPipe HandLandmarker wrapper & model loader
│   ├── gesture_recognizer.py       # Finger counting, 5-gesture mapping & stabilizer
│   ├── video_source.py             # Virtual cam, IP/RTSP stream & screen-cast capture
│   └── overlay.py                  # Landmark skeleton and HUD rendering
├── models/
│   └── hand_landmarker.task        # MediaPipe hand landmark model (auto-downloaded if missing)
├── tests/
│   ├── test_gesture_recognizer.py  # Unit tests for finger geometry, gestures & smoothing
│   └── test_pipeline.py            # Integration tests for MediaPipe, VideoSource & CLI
├── requirements.txt
└── README.md
```

---

## Installation

1. **Create and activate a virtual environment** (recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(On macOS/Linux: `source .venv/bin/activate`)*

2. **Install dependencies**:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. **MediaPipe hand model**:
   The `models/hand_landmarker.task` file is automatically downloaded from Google's official MediaPipe model repository on the first run if it is not already present locally.

---

## Connecting a Mobile Camera (Casting / Streaming)

Choose whichever mobile-camera connection method is available on your phone and PC:

### Method 1: Virtual Camera via Mobile Casting App (Recommended)
Apps such as **DroidCam**, **Iriun Webcam**, **Camo**, **EpocCam**, or **Windows Phone Link (Use as a connected camera)** cast your phone's camera over USB or Wi-Fi as a standard system webcam.

1. Start the app on both your phone and PC until the mobile feed appears in the desktop companion app.
2. List available OpenCV camera indices to find your mobile camera's index:
   ```powershell
   python main.py --list-cameras
   ```
3. Launch using that camera index (typically `1` if your laptop also has a built-in webcam at `0`):
   ```powershell
   python main.py --source 1
   ```

### Method 2: Wi-Fi Mobile IP Camera Stream (HTTP / RTSP)
Apps such as **IP Webcam** (Android) or **DroidCam** expose a direct MJPEG/RTSP URL over local Wi-Fi.

1. Connect your phone and PC to the same Wi-Fi network and start the server in the mobile app.
2. Note the video stream URL shown on the phone (for example, `http://192.168.1.25:8080/video` or `http://192.168.1.25:4747/video`).
3. Run the application with that URL:
   ```powershell
   python main.py --source http://192.168.1.25:8080/video
   ```

### Method 3: Screen Casting Capture (scrcpy, Phone Link, LetsView, Miracast)
If you mirror your phone's screen onto your PC monitor and open the phone's Camera app:

1. Position the cast window at a known location on your screen (e.g., top-left `x=0, y=0`, size `720x1280`).
2. Capture that screen region directly:
   ```powershell
   python main.py --source screen:0,0,720,1280
   ```
   *(Or use `--source screen` to capture the full primary display.)*

---

## Running the Application

```powershell
# Default camera (index 0)
python main.py

# Mobile virtual camera at index 1 without horizontal mirror flip (useful for rear camera)
python main.py --source 1 --no-flip

# Mobile Wi-Fi stream with mirror flip enabled (useful for front camera)
python main.py --source http://192.168.1.25:8080/video --flip

# Adjust temporal smoothing (e.g. faster response: 3 of 5 frames)
python main.py --source 1 --smoothing-window 5 --confirm-frames 3
```

Press **`q`** or **`ESC`** (or close the camera window) to exit.

---

## Running Tests

Install `pytest` if not already installed and run the test suite:

```powershell
python -m pip install pytest
python -m pytest -v
```
