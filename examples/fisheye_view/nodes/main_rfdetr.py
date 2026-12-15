"""Field test pipeline with the RF-DETR box detector (real time):  python main_rfdetr.py      (Ctrl+C stops every node)

    cam_<A> --images_<A>--> det_<A> --+
        |                             +--detections--> fuser --fused--> tracker --tracked--> recorder  (tracks CSV)
        +--> saver_<A>                |          |                                   |
    cam_<B> --images_<B>--> det_<B> --+          +--> vis_det (a window per camera)  +--> vis_traj (map window)
        |
        +--> saver_<B>      (every frame to <OUT>/images/<date>/<hour>/<camera>/<time>.jpg)

One process per node (msight_core.nodes.spin_nodes), talking through the Redis broker:
    docker run -d --name msight-redis -p 6379:6379 redis:7-alpine

Before a field test, set below:
  CAMERAS       camera name -> its RTSP address. The name must be the one in the fusion site file (site/site.json),
                and the camera needs its detection configuration rfdetr_config_<name>.yaml (weights, threshold, the
                camera's intrinsics and locmap). An address of None replays the Mcity recording instead (for trying
                the script without cameras).
  BASEMAP       the map picture the trajectory window draws on
and check fusion_config.yaml / tracking_config.yaml for the site. MSIGHT_SHOW=0: no windows; MSIGHT_OUT: output folder.
"""
import os
import sys
from functools import partial
from pathlib import Path

os.environ.setdefault("MSIGHT_EDGE_DEVICE_NAME", "local")       # before msight_core is imported
HERE = Path(__file__).resolve().parent
os.chdir(HERE)                                                  # the configuration files' paths are relative to here
sys.path.insert(0, str(HERE))

from msight_core.nodes import NodeConfig, spin_nodes  # noqa: E402

CAMERAS = {
    "gs_mcity_1": None,        # "rtsp://<user>:<password>@<address>/<stream>"
    "gs_mcity_2": None,
}
BASEMAP = "../../fullstack/basemap_configs/mcity.png"
OUT = Path(os.environ.get("MSIGHT_OUT", "out/main_rfdetr"))     # saved frames, tracks, viewer recordings
SHOW = os.environ.get("MSIGHT_SHOW", "1") != "0"
REPLAY = "data/mcity_2023-10-13"                                # used for a camera whose address is None
REPLAY_SPEED = float(os.environ.get("MSIGHT_REPLAY_SPEED", 1.0))


def camera(sensor):
    config = NodeConfig(name=f"cam_{sensor}", publish_topic_name=f"images_{sensor}", sensor_name=sensor)
    if CAMERAS[sensor]:
        from msight_core.nodes import RTSPSourceNode
        return RTSPSourceNode(config, CAMERAS[sensor])
    from replay_source import RecordingReplaySourceNode
    return RecordingReplaySourceNode(config, {sensor: f"{REPLAY}/{sensor}"}, start=1697230010, duration=20,
                                     speed=REPLAY_SPEED, jpeg_quality=95)


def detector(sensor):                                           # RF-DETR + localization, one node per camera
    from msight_vision.msight_core import RFDETRDetectionNode
    return RFDETRDetectionNode(
        NodeConfig(name=f"det_{sensor}", subscribe_topic_name=f"images_{sensor}", publish_topic_name="detections"),
        f"rfdetr_config_{sensor}.yaml")


def saver(sensor):                                              # every frame of this camera to a local folder
    from msight_core.nodes import ImageLocalDumperSinkNode
    return ImageLocalDumperSinkNode(
        NodeConfig(name=f"saver_{sensor}", subscribe_topic_name=f"images_{sensor}"), str(OUT / "images"))


def fuser():
    from msight_vision.msight_core import MultiCamFuserNode
    return MultiCamFuserNode(
        NodeConfig(name="fuser", subscribe_topic_name="detections", publish_topic_name="fused", sensor_name="fusion"),
        "fusion_config.yaml")


def tracker():
    from msight_vision.msight_core import SortTrackerNode
    return SortTrackerNode(
        NodeConfig(name="tracker", subscribe_topic_name="fused", publish_topic_name="tracked"),
        "tracking_config.yaml")


def vis_det():                                                  # boxes on the frames; needs include_sensor_data_in_result
    from msight_vision.msight_core import DetectionResults2DViewerNode
    return DetectionResults2DViewerNode(
        NodeConfig(name="vis_det", subscribe_topic_name="detections"),
        show=SHOW, record_dir=OUT / "vis", record_every=5)


def vis_traj():                                                 # trajectories on the map
    from msight_vision.msight_core import RoadUserListViewerNode
    return RoadUserListViewerNode(
        NodeConfig(name="vis_traj", subscribe_topic_name="tracked"), BASEMAP, with_traj=True, show_heading=False,
        show=SHOW, record_dir=OUT / "vis", record_every=5)


def recorder():                                                 # every tracked road user to a CSV file
    from track_recorder import TrackRecorderSinkNode
    return TrackRecorderSinkNode(NodeConfig(name="recorder", subscribe_topic_name="tracked"), str(OUT / "tracks.csv"))


if __name__ == "__main__":
    per_camera = lambda build: [partial(build, c) for c in CAMERAS]                     # noqa: E731
    cameras = per_camera(camera)
    replayed = [build for build, address in zip(cameras, CAMERAS.values()) if not address]
    nodes = [recorder, vis_traj, vis_det, tracker, fuser, *per_camera(detector), *per_camera(saver), *cameras]
    # a replay ends and stops the run; live cameras run until Ctrl+C
    raise SystemExit(spin_nodes(nodes, stop_when_done=replayed, drain_s=15))
