# MSight Vision

MSight Vision is the camera perception module of the MSight roadside intelligence ecosystem. It provides 2D object detection (YOLO and RF-DETR), fisheye localization, multi-camera fusion, multi-object tracking, and state estimation for intelligent transportation deployments.

MSight Base (shared data types) and MSight Core (distributed node runtime) are installed automatically as dependencies.

---

## Prerequisites

- Python 3.10+
- Redis server (`sudo apt install redis-server`)
- Git

For Docker deployment: Docker Engine with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (GPU) or Docker Engine only (CPU).

---

## Quick Start

Choose one of two deployment paths:

| Path | Best for |
|------|----------|
| [Local (venv)](#local-installation) | Development, debugging, direct access to logs |
| [Docker Compose](#docker-deployment) | Reproducible deployments, no display required, browser-based viewer |

---

## Local Installation

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/mcity/Mcity_MSight_Vision.git
cd Mcity_MSight_Vision
python3 -m venv venv
source venv/bin/activate
```

### 2. Install

```bash
pip install -e .
```

This installs MSight Vision and all dependencies including MSight Base, MSight Core, RF-DETR, and Flask.

> **OpenCV note:** MSight Base pulls in `opencv-python-headless`, which conflicts with the GUI viewer node. Fix it after installation:
> ```bash
> pip uninstall -y opencv-python-headless
> pip install --force-reinstall opencv-python
> ```
> This is not required if you use the web viewer (`msight_launch_web_viewer`) or Docker Compose.

### 3. Place calibration files

```
examples/rfdetr/
├── calibration/
│   ├── intrinsics.json        # fisheye camera intrinsics
│   └── locmap.npz             # localization map (x_map, y_map arrays)
├── rfdetr_config.yaml
└── weights/                   # auto-created on first run
```

`intrinsics.json` format:
```json
{ "f": 1234.5, "x0": 960.0, "y0": 540.0 }
```

### 4. Run

```bash
# Single MP4 file
./launch.sh /path/to/video.mp4

# All MP4 files in a folder, played sequentially
./launch.sh /path/to/folder/
```

This opens four terminal tabs — Redis, Video Source, RF-DETR Detector, and Web Viewer. Once all tabs are running, open **http://localhost:9010** in a browser to see detections.

---

## Docker Deployment

No local Python environment needed. The viewer streams to a browser — no display server or `xhost` required.

### 1. Configure

```bash
cp env_sample .env
```

Edit `.env`:

```bash
VIDEO_INPUT=/path/to/video.mp4   # or /path/to/folder/
SENSOR_NAME=my_camera
MSIGHT_EDGE_DEVICE_NAME=mcity_edge
```

### 2. Build

```bash
docker compose --env-file .env build
```

### 3. Run (GPU)

```bash
docker compose --env-file .env up -d
```

### 4. View detections in browser

Open **http://localhost:9010** — the annotated video stream appears automatically once the detector starts processing frames.

### CPU-only (no NVIDIA GPU)

```bash
docker compose --env-file .env \
  -f docker-compose.yml \
  -f docker-compose.cpu.yml up
```

### Pass video inline (no `.env` file)

```bash
VIDEO_INPUT=/path/to/video.mp4 docker compose up
```

### Stop

```bash
docker compose down
```

---

## Model Weights

RF-DETR weights are **not included** in this repository. On first run, if `examples/rfdetr/weights/rfdetr_2xlarge_best.pt` is missing, it downloads automatically from HuggingFace:

- Repo: `mcity-ai/rfdetr_2xlarge`  
- File: `rfdetr_2xlarge_best.pt`

To download manually:
```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('mcity-ai/rfdetr_2xlarge', 'rfdetr_2xlarge_best.pt',
                local_dir='examples/rfdetr/weights')
"
```

In Docker, the weights are downloaded into `./examples/rfdetr/weights/` on the host and reused on subsequent runs.

---

## Configuration

Edit `examples/rfdetr/rfdetr_config.yaml`:

| Key | Description |
|-----|-------------|
| `rfdetr_config.model_name` | Model size: `rfdetr_nano` … `rfdetr_2xlarge` |
| `rfdetr_config.model_path` | Path to weights (relative to config file) |
| `rfdetr_config.num_classes` | Number of classes the model was trained with |
| `rfdetr_config.class_names` | Human-readable class labels (index = class ID) |
| `rfdetr_config.detection_threshold` | Confidence threshold (default `0.2`) |
| `rfdetr_config.sensor_type` | Lens type forwarded to detection result (`fisheye`) |
| `intrinsics` | Path to `intrinsics.json` (relative to config file) |
| `loc_maps` | Path to `.npz` localization map (relative to config file) |

---

## Web Viewer

Both `launch.sh` and Docker Compose use `msight_launch_web_viewer` instead of the legacy `cv2.imshow`-based viewer. It serves an MJPEG stream over HTTP:

- **URL:** `http://<host>:9010`
- **No X11 / display server required**
- Supports multiple simultaneous browser connections
- Shows bounding boxes, bottom-center ground contact points, class IDs, and confidence scores

To run the web viewer standalone:
```bash
msight_launch_web_viewer \
  --name detection_viewer \
  --subscribe-topic detection/my_camera \
  --port 9010
```

---

## Pipeline Architecture

```
Video / RTSP source
        │  camera/<sensor>
        ▼
RF-DETR Detection Node
        │  detection/<sensor>
        ▼
Web Viewer  ──► http://localhost:9010
```

All nodes communicate via Redis pub/sub. Each tab or container runs one node independently.

| Tab / Service | Role |
|---------------|------|
| **Redis** | Message broker between nodes |
| **Video Source** | Reads video frames, publishes to `camera/<sensor>` |
| **RF-DETR Detector** | Subscribes to frames, runs detection, publishes to `detection/<sensor>` |
| **Web Viewer** | Subscribes to detections, streams annotated frames to browser on port 9010 |

---

## Footprint Detection Node

`msight_launch_footprint_detection` runs a footprint detector and the locmap localizer in one node (one publication: detections leave it with lat / lon and a position covariance). The detector class is chosen with `model_config.type`:

| Class | Input | Image network |
|-------|-------|---------------|
| `YoloViewFootprintDetector` (default; the production model `anchor_c`) | Fisheye, cut into upright views | YOLO26 / YOLO11 |
| `RTDETRViewFootprintDetector`, `RFDETRViewFootprintDetector` | Fisheye, cut into upright views | RT-DETR, RF-DETR |
| `ViewFootprintDetector` | Fisheye, cut into upright views | Whatever the checkpoint holds |
| `YoloFootprintDetector`, `RTDETRFootprintDetector`, `RFDETRFootprintDetector`, `FootprintDetector` | The whole frame of a normal camera (described by its intrinsics and orientation, see `msight_vision/detector_footprint.py`) | As above |

All inherit `FootprintDetector` (the view classes through `ViewFootprintDetector`); a class named after a network refuses a checkpoint of another one. The whole-frame classes need weights trained for the camera's kind of image, which are not available yet; the raw fisheye frame without views (`model: fisheye`) is reserved. The rest of this section describes the view detectors. Each fisheye frame is cut into upright pinhole views (a ring of 6 views every 60°, 40° below the horizon, 100° wide, plus one view straight down, all 640 x 640); a YOLO26x network with a stride-4 level and a deformable-attention decoder finds every road user's **ground contact point** and **footprint**. The node subscribes to `ImageData` and publishes `DetectionResultsData` whose objects are `DetectedFootprint2D`:

| Field | Meaning |
|-------|---------|
| `pixel_bottom_center` | Ground contact point in fisheye pixels (vehicle: footprint centre, pedestrian: feet) |
| `box` | Axis-aligned box around the object in the fisheye image |
| `corners` | Footprint corners in fisheye pixels (vehicles / two-wheelers: 4; pedestrians: `[head]`) |
| `class_id`, `family` | `vehicle` → 0, `pedestrian` → 4, `two_wheeler` → 5 by default (`model_config.class_ids`) |
| `score`, `valid` | Heatmap peak probability (what the fuser and tracker use), and the probability of a real road user |
| `lat`, `lon`, `corners_latlon` | Position of the contact point and of the footprint corners, from the camera's locmap (bilinear lookup) |
| `cov` | 2x2 covariance of the position in m² (east / north axes) |
| `view`, `box_view`, `cov_g` | The view the detection came from, its box there, and the network's ground covariance (camera-height units²) |

**Requirements:** an NVIDIA GPU with 8 GB or more, `ultralytics==8.4.183` (the network definition is read from it: layer indices matter), and for `backend: trt` also `onnx` and `tensorrt-cu12`.

**Files to provide** (see `examples/fisheye_view/`):

- `models/footprint_yolo26x_p2_anchor.pt` (the trained detector) and `models/yolo26x.pt` (the base YOLO26x it was built on).
- `nodes/site/site.json` and, per camera (in `calibration/` and `locmaps/`), the calibration `model.json` (intrinsics + pose: the views are cut with it) and `locmap.npz` (pixel → lat / lon), both written by the fisheye calibration tool. An optional `"views"` entry runs only some views of a camera, e.g. to skip those that see no road.

```bash
msight_launch_footprint_detection \
  --name fisheye_view_detector \
  --subscribe-topic camera/gs_main_stadium1 \
  --publish-topic detection/gs_main_stadium1 \
  --det-configs examples/fisheye_view/nodes/fisheye_view_config.yaml
```

One node serves every camera of the site file (frames of other sensors are skipped). The views of one camera overlap, so a road user can be found in two or three of them:

- `model_config.merge_radius_m: null` publishes every view's detections. The multi-camera fuser below needs this: every view is a sensor of its own there.
- Without the key, the node merges one camera's detections that lie within 1.5 m (vehicles) or 0.7 m (pedestrians and two-wheelers) of each other on the ground and keeps the most probable one. Use this when the detections go to a consumer that does not merge views itself (the older fusers, a viewer).

## Multi-Camera Fuser Node

`msight_launch_multicam_fuser` fuses the detections of all cameras of a site into one list of road users (`msight_vision/multicam`, the fuser of the fisheye pipeline). It keeps its own objects between calls: every upright view of every camera is a sensor (`<camera>__<view>`), each object follows the sensor that resolves it best and switches with hysteresis, all sensors' positions are fused by their covariances, and birth rules decide which camera may start an object (no farther than 35 m from it, and only the camera closest to that place). `msight_vision/multicam/multicam_fuser.py` documents the algorithm and every parameter.

The node subscribes to one topic carrying the `DetectionResultsData` of every camera and publishes `RoadUserListData`. Each camera keeps only its latest frame; the fuser runs once every present camera has a new frame, and a camera silent for `absent_s` (1.1 s) is not waited for. Each `RoadUserPoint` carries:

| Field | Meaning |
|-------|---------|
| `lat`, `lon`; `x`, `y` | Latitude, longitude of the fused position (`x` = latitude, `y` = longitude, the same values) |
| `category`, `confidence` | Class id and score of the source detection |
| `speed`, `heading`, `velocity` | The fuser's velocity: m/s; degrees clockwise from north in (-180, 180], the state estimator's convention (only above 1 m/s); and `[east, north]` m/s |
| `length`, `width`, `footprint` | Vehicle footprint: size in metres, and its 4 ground corners `[[lat, lon] x 4]`, the source detection's corners moved onto the fused position |
| `position_cov`, `conf_int_2sigma` | 2x2 covariance of the position (m², east / north) and its 2σ along the worst direction (m) |
| `fuser_id`, `source_sensor` | The fuser's object id, and the sensor whose detection drives the object |
| `sensor_data` | Sensor → its detection, source first; `box` is the detection's box in that sensor's own view (trackers follow its motion), `box_fisheye` the box in the fisheye image |

These fields are defined in `msight_base.RoadUserPoint` (its docstring gives units and frames); `position_cov`, `source_sensor`, `fuser_id`, `velocity`, `footprint`, `lat` and `lon` need `msight-base` 0.1.3 or newer.

```bash
# both cameras publish to one topic; one detection node, one fuser, one tracker
msight_launch_footprint_detection --name detector -st camera/main_stadium -pt detection/main_stadium \
  --det-configs examples/fisheye_view/nodes/fisheye_view_config.yaml
msight_launch_multicam_fuser --name fuser -st detection/main_stadium -pt fused/main_stadium \
  --sensor-name main_stadium --fusion-config examples/fisheye_view/nodes/fusion_config.yaml
msight_launch_sort_tracker --name tracker -st fused/main_stadium -pt tracks/main_stadium \
  --tracking-configs examples/fisheye_view/nodes/tracking_config.yaml
```

The detector can also be used without a node:

```python
from msight_vision import YoloViewFootprintDetector, LocmapLocalizer

detector = YoloViewFootprintDetector("weights/footprint_yolo26x_p2_anchor.pt", {"gs_main_stadium1": "site/gs_main_stadium1/model.json"})
result = detector.detect(bgr_fisheye_frame, timestamp, "fisheye", "gs_main_stadium1")
LocmapLocalizer("site/gs_main_stadium1/locmap.npz").localize(result)
```

---

## CLI Entry Points

| Command | Description |
|---------|-------------|
| `msight_launch_rfdetr_detection` | RF-DETR detection node |
| `msight_launch_yolo_onestage_detection` | YOLO detection node |
| `msight_launch_footprint_detection` | Footprint detection node (detector + locmap localizer) |
| `msight_launch_mp4_folder` | Folder video source (cycles through `.mp4` files) |
| `msight_launch_rtsp` | RTSP / single-file video source |
| `msight_launch_web_viewer` | Browser-based detection viewer (MJPEG, port configurable) |
| `msight_launch_2d_viewer` | Desktop viewer (`cv2.imshow`, requires display) |
| `msight_launch_sort_tracker` | Multi-object tracking node |
| `msight_launch_custom_fuser` | Multi-camera fusion node (fuser class loaded from a file) |
| `msight_launch_multicam_fuser` | Multi-camera fuser node of the fisheye pipeline |
| `msight_launch_finite_difference_state_estimator` | Kinematic state estimation node |
| `msight_launch_road_user_list_viewer` | Road-user list desktop viewer |

Use `--help` on any command for argument details.

---

## Repository Structure

```
Mcity_MSight_Vision/
├── launch.sh                    # Local pipeline launcher (gnome-terminal tabs)
├── docker-compose.yml           # Docker pipeline launcher (GPU)
├── docker-compose.cpu.yml       # Docker CPU-only override
├── .env.example                 # Docker environment template
├── pyproject.toml
├── cli/                         # Entry-point scripts
├── docker/                      # Dockerfiles
│   ├── Dockerfile               # GPU production build
│   ├── Dockerfile-cpu           # CPU production build
│   └── Dockerfile-local         # GPU editable-install build (used by Compose)
├── msight_vision/
│   ├── footprint/               # Fisheye footprint detector (views, network, TensorRT)
│   ├── multicam/                # Multi-camera fuser of the fisheye pipeline
│   └── msight_core/             # Detection, tracking, fusion, state estimation, viewer nodes
└── examples/
    ├── fisheye_view/
    │   ├── main.py              # Fisheye view pipeline without nodes: python main.py -c config.yaml
    │   ├── config.yaml          # Its configuration (data, locmaps, detector, fuser, tracker)
    │   ├── calibration/         # Per-camera calibration model (.json)
    │   ├── locmaps/             # Per-camera localization map (.npz, user-provided, gitignored)
    │   ├── models/              # Detector checkpoint + yolo26x.pt (user-provided, gitignored)
    │   ├── sample_data/         # One image folder per camera (user-provided, gitignored)
    │   └── nodes/               # Node configurations (detection, fuser, tracker), site.json, local run scripts
    └── rfdetr/
        ├── rfdetr_config.yaml   # Pipeline configuration
        ├── calibration/         # intrinsics.json + locmap.npz (user-provided)
        └── weights/             # Model checkpoint (auto-downloaded, gitignored)
```

---

## License

BSD 3-Clause License. See [LICENSE](LICENSE) for details.

## Contact

Issues and collaboration: https://github.com/mcity/Mcity_MSight_Vision/issues

## Main Developers

- Rusheng Zhang
- Depu Meng
- Haoyu Han
