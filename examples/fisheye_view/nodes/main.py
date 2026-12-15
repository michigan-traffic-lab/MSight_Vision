"""The whole fisheye pipeline from one script:  python main.py      (Ctrl+C stops every node)

    cam1 --+                                                               +--> vis_traj   (map window)
           +--images--> det --detections--> fuser --fused--> tracker --tracked--> recorder   (tracks CSV)
    cam2 --+     |               |
                 +--> saver      +--> vis_det   (a window per camera: boxes and footprints on the frame)
                 (every frame to a local folder, one folder per camera)

For development, one-off runs and field tests, without supervisor or Docker Compose. Each function below builds one
node; msight_core.nodes.spin_nodes gives each its own process and spins them together, talking through the Redis
broker as in a deployment. Needs a broker, e.g.
    docker run -d --name msight-redis -p 6379:6379 redis:7-alpine

PER_CAMERA below chooses between one image topic, detection node and saver for all cameras (above), and one of each
per camera (images_<camera> topics). A detection node needs about 6 GB of GPU memory with TensorRT (4 GB with
cuda_graph: false in its configuration), so one per camera needs a GPU with that much memory for each.

Here the cameras are simulated by replaying a recording. For live cameras, change `camera()` (see there) and the
names in CAMERAS, which must be the cameras' names in the site file (nodes/site/site.json).
"""
import os
import sys
from functools import partial
from pathlib import Path

os.environ.setdefault("MSIGHT_EDGE_DEVICE_NAME", "local")       # before msight_core is imported
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                                  # the configuration files' paths are relative to here
sys.path.insert(0, str(HERE))
_RFDETR_M = HERE.parent / "models" / "rf-detr-medium.pth"         # RF-DETR-M's COCO checkpoint, which the footprint network
if _RFDETR_M.exists():                                          # on raw fisheye frames is built on; else rfdetr downloads it
    os.environ.setdefault("RFDETR_CKPT", str(_RFDETR_M))

from msight_core.nodes import NodeConfig, spin_nodes  # noqa: E402

CAMERAS = ["gs_mcity_1", "gs_mcity_2"]
PER_CAMERA = os.environ.get("MSIGHT_PER_CAMERA", "0") == "1"    # a detection node and a saver per camera
RECORDING = "data/mcity_2023-10-13"                             # replayed in place of the live streams
OUT = Path(os.environ.get("MSIGHT_OUT", "out/main"))            # saved frames, tracks, viewer recordings
# TensorRT; PyTorch instead: fisheye_view_config.yaml
DET_CONFIG = os.environ.get("MSIGHT_DET_CONFIG", "fisheye_view_config_trt.yaml")
BASEMAP = "../../fullstack/basemap_configs/mcity.png"
SHOW = os.environ.get("MSIGHT_SHOW", "1") != "0"                # MSIGHT_SHOW=0: no windows (a machine without a screen)
SPEED = float(os.environ.get("MSIGHT_REPLAY_SPEED", 0.3))       # replay speed; 1: real time
# MSIGHT_NORMAL_CAMERAS=1: the whole-frame detector on normal cameras, simulated by one view of each fisheye camera
# (python make_normal_cameras.py once), in place of the view detector on the fisheye frames
NORMAL_CAMERAS = os.environ.get("MSIGHT_NORMAL_CAMERAS", "0") == "1"
if NORMAL_CAMERAS:
    DET_CONFIG = os.environ.get("MSIGHT_DET_CONFIG", "footprint_config_trt.yaml")
FUSION_CONFIG = "fusion_config_normal.yaml" if NORMAL_CAMERAS else "fusion_config.yaml"
# MSIGHT_RFDETR=1: the RF-DETR box detector on the raw fisheye frames (one network call per frame: real time) in place
# of the view footprint detector
RFDETR = os.environ.get("MSIGHT_RFDETR", "0") == "1"
if RFDETR:
    PER_CAMERA = True                     # MSight's RFDETRDetectionNode serves one camera: rfdetr_config_<camera>.yaml
# MSIGHT_FISHEYE_FOOTPRINT=1: the footprint network on the raw fisheye frames (one network call per frame, and the
# output keeps the footprint); the same detection node as the view detector, another configuration file
if os.environ.get("MSIGHT_FISHEYE_FOOTPRINT", "0") == "1":
    DET_CONFIG = os.environ.get("MSIGHT_DET_CONFIG", "footprint_fisheye_config.yaml")


def image_topic(sensor):
    return f"images_{sensor}" if PER_CAMERA else "images"


def camera(sensor):
    # A live camera instead:
    #   from msight_core.nodes import RTSPSourceNode
    #   return RTSPSourceNode(NodeConfig(name=f"cam_{sensor}", publish_topic_name=image_topic(sensor),
    #                                    sensor_name=sensor), "rtsp://<address of this camera>")
    if NORMAL_CAMERAS:
        from view_camera_source import ViewCameraReplaySourceNode as RecordingReplaySourceNode
    else:
        from replay_source import RecordingReplaySourceNode
    return RecordingReplaySourceNode(
        NodeConfig(name=f"cam_{sensor}", publish_topic_name=image_topic(sensor), sensor_name=sensor),
        {sensor: f"{RECORDING}/{sensor}"}, start=1697230010, duration=20, speed=SPEED, jpeg_quality=95)


def saver(sensor=None):                                         # <OUT>/images/<date>/<hour>/<sensor>/<time>.jpg
    from msight_core.nodes import ImageLocalDumperSinkNode
    name = f"saver_{sensor}" if sensor else "saver"
    return ImageLocalDumperSinkNode(
        NodeConfig(name=name, subscribe_topic_name=image_topic(sensor)), str(OUT / "images"))


def detector(sensor=None):                                      # detector + localizer
    from msight_vision.msight_core import FootprintDetectionNode, RFDETRDetectionNode
    name = f"det_{sensor}" if sensor else "det"
    config = NodeConfig(name=name, subscribe_topic_name=image_topic(sensor), publish_topic_name="detections")
    if RFDETR:
        return RFDETRDetectionNode(config, f"rfdetr_config_{sensor}.yaml")
    return FootprintDetectionNode(config, DET_CONFIG)


def fuser():
    from msight_vision.msight_core import MultiCamFuserNode
    return MultiCamFuserNode(
        NodeConfig(name="fuser", subscribe_topic_name="detections", publish_topic_name="fused", sensor_name="fusion"),
        FUSION_CONFIG)


def tracker():
    from msight_vision.msight_core import SortTrackerNode
    return SortTrackerNode(
        NodeConfig(name="tracker", subscribe_topic_name="fused", publish_topic_name="tracked"),
        "tracking_config.yaml")


def vis_det():                                                  # needs det_config.include_sensor_data_in_result: true
    from msight_vision.msight_core import DetectionResults2DViewerNode
    return DetectionResults2DViewerNode(
        NodeConfig(name="vis_det", subscribe_topic_name="detections"),
        show=SHOW, record_dir=OUT / "vis", record_every=5)


def vis_traj():
    from msight_vision.msight_core import RoadUserListViewerNode
    return RoadUserListViewerNode(
        NodeConfig(name="vis_traj", subscribe_topic_name="tracked"), BASEMAP, with_traj=True, show_heading=False,
        show=SHOW, record_dir=OUT / "vis", record_every=5)


def recorder():
    from track_recorder import TrackRecorderSinkNode
    return TrackRecorderSinkNode(NodeConfig(name="recorder", subscribe_topic_name="tracked"), str(OUT / "tracks.csv"))


if __name__ == "__main__":
    cameras = [partial(camera, c) for c in CAMERAS]
    per_camera = lambda build: [partial(build, c) for c in CAMERAS] if PER_CAMERA else [build]
    nodes = [recorder, vis_traj, vis_det, tracker, fuser, *per_camera(detector), *per_camera(saver), *cameras]
    # stop_when_done: only for the replay, which ends; live cameras run until Ctrl+C
    raise SystemExit(spin_nodes(nodes, stop_when_done=cameras, drain_s=15))
