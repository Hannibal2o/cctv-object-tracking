# CCTV Class-Agnostic Object Tracking (OpenCV CSRT & KCF)

A CPU-only, class-agnostic object tracking application for Windows built with Python 3.10 and OpenCV (`opencv-contrib-python`). Designed for commercial deployment on Intel 13th-gen CPU hardware (e.g., Core i5 / Core i7) without GPUs, neural networks, or restrictive copyleft dependencies.

## Features

- **Class-Agnostic Tracking:** Track any object by drawing a manual bounding box—no object detector or class recognition required.
- **Two Independent Trackers:**
  - **CSRT** (`cv2.TrackerCSRT`): Higher accuracy, better scale/occlusion handling (~30+ FPS on 13th-gen Intel CPUs at 640×480).
  - **KCF** (`cv2.TrackerKCF`): Very fast, lower CPU overhead (~200+ FPS on 13th-gen Intel CPUs at 640×480).
- **Decoupled 3-Thread Architecture:**
  - **Capture thread:** Continuously reads frames and retains only the newest frame (no stale-frame queue buildup).
  - **Tracking thread:** Processes unique frames only, measuring **Processing FPS** and per-frame **Update time (ms)** independently of display refresh.
  - **Display loop:** Renders smooth live video, bounding boxes, center coordinates `(X, Y)`, and HUD telemetry at **Output FPS**.
- **Interactive Switching & Recovery:** Switch between CSRT and KCF on the fly, reinitialize with the most recent valid bounding box, and safely transition to `LOST` without silently reinitializing on arbitrary regions.
- **Sequential Benchmark Mode:** Runs CSRT then KCF on the exact same video source and initial bounding box, exporting a comparison CSV.

## Project Structure

- `cctv_segmentation.py` — Main application (capture/tracking/display loops, mouse/keyboard UI, and benchmark mode).
- `trackers.py` — Independent `CSRTTracker` and `KCFTracker` wrappers and bounding-box validation.
- `requirements.txt` — Pinned Python dependencies.
- `THIRD_PARTY_LICENSES.md` — Third-party dependency license inventory (Apache 2.0 / BSD 3-Clause / PSF).
- `cctv_segmentation_qtinysam_backup.py` — Backup of the previous Q-TinySAM + Farneback optical-flow implementation.

## Installation Guide (Windows, Python 3.10)

1. **Clone the repository:**
   ```cmd
   git clone <YOUR_PRIVATE_REPO_URL>
   cd qtinysam_cctv
   ```

2. **Create and activate a Python 3.10 virtual environment:**
   ```cmd
   py -3.10 -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   > **Important:** Install `opencv-contrib-python` (not `opencv-python`), as `TrackerCSRT` and `TrackerKCF` are part of OpenCV's contrib modules. If `opencv-python` is already installed, uninstall it first.
   ```cmd
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Verify tracker availability:**
   ```cmd
   python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'TrackerCSRT_create'), hasattr(cv2, 'TrackerKCF_create'))"
   ```
   Expected output: `4.10.0 True True`

## Usage

### Interactive Webcam / Video Tracking

- **Start with CSRT (recommended default):**
  ```cmd
  python cctv_segmentation.py --source 0 --tracker csrt
  ```
- **Start with KCF:**
  ```cmd
  python cctv_segmentation.py --source 0 --tracker kcf
  ```
- **Use a video file instead of webcam:**
  ```cmd
  python cctv_segmentation.py --source path\to\video.mp4 --tracker csrt
  ```

### Controls

| Input | Action |
| --- | --- |
| **Left Mouse Drag & Release** | Draw bounding box and initialize the active tracker |
| **`1`** | Switch to **CSRT** (reinitializes on most recent valid box if available) |
| **`2`** | Switch to **KCF** (reinitializes on most recent valid box if available) |
| **`R`** | Reset / reinitialize the current tracker using the last valid box |
| **`C`** | Clear current selection (`IDLE`) |
| **`Q` or `ESC`** | Exit application |

### Benchmark Mode

Run CSRT first and KCF second sequentially on the same video and initial bounding box:

- **Interactive ROI selection on frame 0:**
  ```cmd
  python cctv_segmentation.py --benchmark --source path\to\video.mp4 --benchmark-csv benchmark_results.csv
  ```
- **Headless / automated benchmark with explicit bounding box (`x,y,w,h`):**
  ```cmd
  python cctv_segmentation.py --benchmark --source path\to\video.mp4 --bbox 100,180,60,60 --no-display --benchmark-csv benchmark_results.csv
  ```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--source` | `0` | Webcam index (e.g. `0`) or video file path |
| `--tracker` | `csrt` | Initial tracker (`csrt` or `kcf`) |
| `--display-width` | `1280` | Maximum display window width in pixels |
| `--display-fps` | `30.0` | Target display refresh rate |
| `--benchmark` | `False` | Run sequential CSRT vs KCF benchmark |
| `--bbox` | `None` | Initial `x,y,w,h` bounding box for benchmark mode |
| `--benchmark-csv` | `benchmark_results.csv` | Output CSV path for benchmark results |
| `--max-frames` | `0` | Optional frame limit in benchmark mode (`0` = full video) |
| `--no-display` | `False` | Disable GUI window during benchmark mode |

## Licensing

Intended for commercial use with permissive dependencies only. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the full inventory.
