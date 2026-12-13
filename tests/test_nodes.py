"""The fisheye pipeline's nodes, called directly (no broker): configuration, message types, pairing, timing."""
import json

import numpy as np
import pytest
import yaml
from msight_base import RoadUserPoint
from msight_core.data import DetectionResultsData, RoadUserListData
from msight_core.nodes import NodeConfig

from conftest import ground_to_latlon, pixel_of
from msight_vision import LocmapLocalizer
from msight_vision.base import DetectedFootprint2D, DetectionResult2D
from msight_vision.msight_core import MultiCamFuserNode, SortTrackerNode


def wire(message, cls):
    """A message as the next node receives it."""
    return cls.deserialize(message.serialize())


def detections_message(locmaps, camera, ts, east=0.0, north=2.0):
    x, y = pixel_of(east, north)
    obj = DetectedFootprint2D(box=[x - 8, y - 8, x + 8, y + 8], class_id=0, score=0.9, pixel_bottom_center=[x, y],
                              family="vehicle", valid=0.9, view="nadir", box_view=[300.0, 300.0, 340.0, 330.0],
                              cov_g=[[0.0004, 0.0], [0.0, 0.0004]])
    result = DetectionResult2D([obj], ts, "fisheye")
    LocmapLocalizer(locmaps[camera]).localize(result)
    return wire(DetectionResultsData(result, capture_timestamp=ts, sensor_name=camera), DetectionResultsData)


@pytest.fixture
def fuser_config(tmp_path, locmaps):
    site = {"origin": [42.3009, -83.6986],
            "cameras": {name: {"model": f"{name}.json", "locmap": str(path)} for name, path in locmaps.items()}}
    (tmp_path / "site.json").write_text(json.dumps(site))
    path = tmp_path / "fusion_config.yaml"
    path.write_text(yaml.safe_dump({"site": str(tmp_path / "site.json"),
                                    "fuser_config": {"min_score": 0.35, "absent_s": 1.1, "params": {"NEW_MAX_RANGE_M": 35.0}}}))
    return path


def tracker_config(tmp_path, **tracker):
    path = tmp_path / "tracking_config.yaml"
    path.write_text(yaml.safe_dump({"tracker_config": tracker}))
    return path


def road_users(ts, east, north=0.0):
    lat, lon = ground_to_latlon(east, north)
    msg = RoadUserListData(road_user_list=[RoadUserPoint(x=lat, y=lon, category=0, confidence=0.9, sensor_data={})],
                           capture_timestamp=ts, sensor_name="fusion")
    return wire(msg, RoadUserListData)


# ---- multi-camera fuser node


def test_fuser_node_waits_for_every_present_camera(no_broker, fuser_config, locmaps):
    node = MultiCamFuserNode(NodeConfig(sensor_name="fusion"), fuser_config)
    assert node.process(detections_message(locmaps, "cam_a", 100.00)) is not None    # cam_b not seen yet: alone
    assert node.process(detections_message(locmaps, "cam_b", 100.02)) is None        # waits for cam_a's next frame
    assert node.process(detections_message(locmaps, "cam_b", 100.12)) is None        # a newer cam_b frame replaces it
    out = node.process(detections_message(locmaps, "cam_a", 100.10))
    assert isinstance(out, RoadUserListData)
    assert out.sensor_name == "fusion"
    assert float(out.capture_timestamp) == pytest.approx(100.12)                     # the call's time
    out = wire(out, RoadUserListData)
    assert len(out.road_user_list) == 1
    p = out.road_user_list[0]
    assert set(p.sensor_data) == {"cam_a__nadir", "cam_b__nadir"}
    assert p.fuser_id is not None and p.source_sensor in p.sensor_data and p.position_cov is not None


def test_fuser_node_goes_on_when_a_camera_falls_silent(no_broker, fuser_config, locmaps):
    node = MultiCamFuserNode(NodeConfig(sensor_name="fusion"), fuser_config)
    node.process(detections_message(locmaps, "cam_a", 100.0))
    node.process(detections_message(locmaps, "cam_b", 100.0))
    assert node.process(detections_message(locmaps, "cam_a", 100.1)) is not None     # both cameras: fused
    assert node.process(detections_message(locmaps, "cam_a", 100.2)) is None         # cam_b still expected
    out = node.process(detections_message(locmaps, "cam_a", 101.3))                  # cam_b silent > absent_s
    assert out is not None
    assert set(out.road_user_list[0].sensor_data) == {"cam_a__nadir"}


def test_fuser_node_skips_cameras_that_are_not_in_the_site(no_broker, fuser_config, locmaps):
    node = MultiCamFuserNode(NodeConfig(sensor_name="fusion"), fuser_config)
    msg = detections_message(locmaps, "cam_a", 100.0)
    msg.sensor_name = "somewhere_else"
    assert node.process(msg) is None


def test_fuser_node_needs_a_sensor_name_for_its_output(no_broker, fuser_config):
    with pytest.raises(AssertionError):
        MultiCamFuserNode(NodeConfig(), fuser_config)


def test_fuser_node_rejects_a_sensor_list_outside_the_site(no_broker, fuser_config):
    cfg = yaml.safe_load(fuser_config.read_text())
    cfg["fuser_config"]["sensor_list"] = ["cam_a", "cam_z"]
    fuser_config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        MultiCamFuserNode(NodeConfig(sensor_name="fusion"), fuser_config)


# ---- tracker node


def test_tracker_node_default_is_sort(no_broker, tmp_path):
    from msight_vision import SortTracker
    node = SortTrackerNode(NodeConfig(), tracker_config(tmp_path, max_age=3, min_hits=1))
    assert isinstance(node.tracker, SortTracker) and node.use_timestamps is False
    out = node.process(road_users(100.0, 0.0))
    assert isinstance(out, RoadUserListData)


def test_tracker_node_passes_params_and_capture_times_to_geotracker(no_broker, tmp_path):
    from msight_vision import GeoTracker
    node = SortTrackerNode(NodeConfig(), tracker_config(
        tmp_path, class_name="GeoTracker", min_hits=2, use_filtered_position=True,
        params={"confirmation_window": 4, "max_lost_seconds": 2.2, "vehicle_max_speed": 20.0}))
    assert isinstance(node.tracker, GeoTracker) and node.use_timestamps is True
    assert node.tracker.confirmation_window == 4 and node.tracker.max_lost_seconds == 2.2
    assert node.tracker.speed[False] == 20.0
    # 10 m/s with frames 0.5 s apart: only real capture times keep this one track (5 m per call)
    outs = [wire(node.process(road_users(100.0 + 0.5 * k, 5.0 * k)), RoadUserListData) for k in range(6)]
    ids = {p.traj_id for o in outs for p in o.road_user_list}
    assert len(outs[-1].road_user_list) == 1 and len(ids) == 1


def test_tracker_node_restarts_after_a_gap_with_new_ids(no_broker, tmp_path):
    node = SortTrackerNode(NodeConfig(), tracker_config(tmp_path, class_name="GeoTracker", min_hits=1, restart_gap_s=1.1))
    first = node.process(road_users(100.0, 0.0)).road_user_list[0].traj_id
    again = node.process(road_users(100.1, 0.1)).road_user_list[0].traj_id
    after = node.process(road_users(105.0, 0.2)).road_user_list[0].traj_id           # 4.9 s without data
    assert first == again and after != first
    assert int(after) > int(first)                                                   # ids stay unique over restarts


def test_tracker_node_can_ignore_capture_times(no_broker, tmp_path):
    node = SortTrackerNode(NodeConfig(), tracker_config(tmp_path, class_name="GeoTracker", use_capture_time=False))
    assert node.use_timestamps is False
    assert isinstance(node.process(road_users(100.0, 0.0)), RoadUserListData)
