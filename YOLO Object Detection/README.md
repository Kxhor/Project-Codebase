# Real-Time Object Detection Using YOLOv8 and OpenCV

A Python computer vision application that connects OpenCV to a live mobile camera feed and performs real-time object detection using a pre-trained **YOLOv8** (`yolov8n.pt`) model.

Detections are strictly filtered to five everyday object categories:
- **Person**
- **Laptop**
- **Bottle**
- **Keyboard**
- **Remote**

Each detected object is highlighted live with a bounding box, class name, and confidence score.

## Project Structure

```text
.
├── detect.py          # Main real-time detection application
├── requirements.txt   # Python dependencies
└── README.md          # Setup, mobile camera instructions, and usage
```

## Prerequisites

- Python 3.9+
- A smartphone (Android or iOS) and a computer on the same Wi-Fi network (for network streaming) or connected via USB/Wi-Fi (for a virtual camera app)

## Installation

1. Open a terminal in the project directory.
2. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

> **Note:** On the first run, Ultralytics automatically downloads the pre-trained `yolov8n.pt` weights file.

## Connecting Your Mobile Camera Feed

Choose **either** a network camera stream **or** a virtual camera device.

### Option A: Network Camera Stream (Recommended for Quick Setup)

#### Android — Using *IP Webcam*
1. Connect your phone and computer to the **same Wi-Fi network**.
2. Install **IP Webcam** from the Google Play Store.
3. Open the app, scroll down, and tap **Start server**.
4. Note the IPv4 address shown at the bottom of the screen (for example, `http://192.168.1.25:8080`).
5. Append `/video` to form the MJPEG stream URL:
   ```text
   http://192.168.1.25:8080/video
   ```
6. Run the application with that URL:
   ```bash
   python detect.py --source http://192.168.1.25:8080/video
   ```

#### Android / iOS — Using *DroidCam* over Wi-Fi
1. Connect your phone and computer to the **same Wi-Fi network**.
2. Install and open **DroidCam** on your phone.
3. Note the Wi-Fi IP and Port shown in the app (for example, `192.168.1.25` and `4747`).
4. Run the application with the `/video` stream endpoint:
   ```bash
   python detect.py --source http://192.168.1.25:4747/video
   ```

*(Any OpenCV-compatible HTTP/MJPEG or RTSP camera stream URL such as `rtsp://user:pass@192.168.1.25:554/stream` is also supported.)*

### Option B: Virtual Camera Device (USB or Wi-Fi)

#### Android / iOS — Using *DroidCam*, *Iriun Webcam*, or *Camo*
1. Install the mobile app on your phone and the companion desktop client on your computer (e.g., **DroidCam Client**, **Iriun Webcam**, or **Camo Studio**).
2. Connect your phone to your computer via USB or Wi-Fi and start the camera feed in the desktop client so it appears as a webcam device.
3. Run the application using the virtual camera device index:
   - If your computer has no built-in webcam, use index `0`:
     ```bash
     python detect.py --source 0
     ```
   - If your computer has a built-in webcam (usually index `0`), your mobile virtual camera is typically index `1` (or `2`):
     ```bash
     python detect.py --source 1
     ```

## Running the Application

Run with a mobile network stream:
```bash
python detect.py --source http://192.168.1.25:8080/video
```

Run with a virtual camera device index:
```bash
python detect.py --source 1
```

You can also configure the source using the `CAMERA_SOURCE` environment variable:

**Windows (PowerShell):**
```powershell
$env:CAMERA_SOURCE="http://192.168.1.25:8080/video"
python detect.py
```

**macOS / Linux:**
```bash
CAMERA_SOURCE="http://192.168.1.25:8080/video" python detect.py
```

### Command-Line Options

| Option | Short | Default | Description |
| --- | --- | --- | --- |
| `--source` | `-s` | `CAMERA_SOURCE` or `0` | Virtual camera index (`0`, `1`, ...) or stream URL (`http://...`, `rtsp://...`) |
| `--model` | `-m` | `yolov8n.pt` | Pre-trained YOLOv8 COCO weights file |
| `--conf` | `-c` | `0.40` | Minimum confidence threshold (`0.0` to `1.0`) |

### Controls

- Press **`q`** or **`Esc`** (or close the video window) to stop the application cleanly.

## Troubleshooting

- **Failed to open camera source (network stream):** Verify the phone and computer are on the same Wi-Fi network, confirm the IP address and port in the app, and test the URL in a browser first. Check that Windows Firewall is not blocking the connection.
- **Failed to open camera source (virtual camera):** Ensure the mobile virtual camera desktop client is running and streaming, close other apps using the camera (Zoom, Teams, browser tabs), and try `--source 0`, `--source 1`, or `--source 2`.
- **Stream disconnects mid-run:** The application retries briefly on dropped frames and exits cleanly with an error message if the camera feed stays unreachable.
