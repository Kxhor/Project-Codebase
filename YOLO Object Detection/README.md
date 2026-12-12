# YOLO Object Detection

Real-time object detection using a pre-trained YOLOv8 (`yolov8n.pt`) model and OpenCV. Connects to a webcam, virtual mobile camera, or HTTP/MJPEG/RTSP network stream and draws bounding boxes, class labels, and confidence scores filtered to five COCO categories: Person, Laptop, Bottle, Keyboard, and Remote.

## Technologies Used

- Python 3.9+
- Ultralytics YOLOv8 (`ultralytics`)
- OpenCV (`opencv-python`)
- NumPy

## Project Structure

```text
YOLO Object Detection/
├── detect.py          # Live camera capture, class filtering, and OpenCV overlay
├── requirements.txt   # Python dependencies
└── README.md          # Project documentation
```

## Prerequisites

- Python 3.9 or higher
- A webcam, a virtual camera app (such as DroidCam, Iriun Webcam, or Camo), or a smartphone streaming over local Wi-Fi (such as IP Webcam or DroidCam HTTP)
- Internet access on the first run so Ultralytics can download `yolov8n.pt`

## Installation

From the repository root:

```powershell
cd "YOLO Object Detection"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.

## Execution

Run with a local webcam or virtual camera index:

```powershell
python detect.py --source 0
```

Run with a mobile Wi-Fi stream URL (for example, IP Webcam on Android or DroidCam over Wi-Fi):

```powershell
python detect.py --source http://192.168.1.25:8080/video
```

You can also pass the source via the `CAMERA_SOURCE` environment variable:

```powershell
$env:CAMERA_SOURCE="http://192.168.1.25:8080/video"
python detect.py
```

### Command-Line Options

| Option | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--source` | `-s` | `CAMERA_SOURCE` or `0` | Camera index (`0`, `1`, ...) or stream URL (`http://...`, `rtsp://...`) |
| `--model` | `-m` | `yolov8n.pt` | Pre-trained YOLOv8 COCO weights file |
| `--conf` | `-c` | `0.40` | Minimum confidence threshold (`0.0` to `1.0`) |

Press `q` or `Esc` (or close the window) to stop the program.

## Expected Output

The terminal prints the loaded model, connected camera source, and the five active target classes. An OpenCV window opens displaying the live video feed with color-coded bounding boxes, class names, and confidence scores (for example, `Person 0.87`, `Laptop 0.81`) only for the five configured object categories.

## Testing

Verify syntax and CLI argument parsing without needing an active camera:

```powershell
python -m py_compile detect.py
python detect.py --help
```

To verify live detection with a connected camera or stream, run `python detect.py --source <camera_index_or_url>` and confirm bounding boxes appear for the target objects.

## Troubleshooting

- **Failed to open camera source (network stream):** Confirm the phone and computer are on the same Wi-Fi network, verify the stream URL in a browser, and check firewall settings.
- **Failed to open camera source (virtual camera):** Close other apps locking the webcam and try `--source 0`, `--source 1`, or `--source 2`. On Windows, `detect.py` automatically falls back to DirectShow (`CAP_DSHOW`) for integer camera indices.
- **Stream disconnects during execution:** The script retries up to 30 consecutive failed frame reads before exiting with a `ConnectionError`.
