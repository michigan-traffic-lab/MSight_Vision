import numpy as np
import pytest
from msight_base import RoadUserPoint

from conftest import ground_to_latlon, latlon_to_ground, pixel_of
from msight_vision import LocmapLocalizer, MultiCamFootprintFuser
from msight_vision.base import DetectedFootprint2D, DetectionResult2D
from msight_vision.fuser import FuserBase


def detection(east, north, view="nadir", class_id=0, score=0.9, half=(1.0, 2.2)):
    """A localized-ready detection whose contact point is the ground point (east, north)."""
    x, y = pixel_of(east, north)
    family = "vehicle" if class_id == 0 else "pedestrian"
    corners = [list(pixel_of(east + a * half[0], north + b * half[1])) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return DetectedFootprint2D(box=[x - 8, y - 8, x + 8, y + 8], class_id=class_id, score=score,
                               pixel_bottom_center=[x, y], family=family, valid=0.9, view=view,
                               corners=corners if class_id == 0 else [[x, y - 6]], box_view=[300.0, 300.0, 340.0, 330.0],
                               cov_g=[[0.0004, 0.0], [0.0, 0.0004]])


def frame(locmaps, per_camera, ts):
    """{camera: [detections]} -> the localized detection buffer of one fuser call."""
    buffer = {}
    for cam, dets in per_camera.items():
        result = DetectionResult2D(dets, ts, "fisheye")
        LocmapLocalizer(locmaps[cam]).localize(result)
        buffer[cam] = result
    return buffer


def test_inherits_the_fuser_base():
    assert issubclass(MultiCamFootprintFuser, FuserBase)


def test_two_cameras_seeing_one_car_give_one_road_user(locmaps):
    fuser = MultiCamFootprintFuser(locmaps)
    out = []
    for k in range(5):
        east = 1.0 * k                                            # 10 m/s to the east
        out = fuser.fuse(frame(locmaps, {"cam_a": [detection(east, 2.0)], "cam_b": [detection(east, 2.0)]}, 100.0 + 0.1 * k))
    assert len(out) == 1
    p = out[0]
    assert isinstance(p, RoadUserPoint)
    assert latlon_to_ground(p.x, p.y) == pytest.approx((4.0, 2.0), abs=0.05)
    assert int(p.category) == 0 and p.timestamp == pytest.approx(100.4)
    assert set(p.sensor_data) == {"cam_a__nadir", "cam_b__nadir"}
    assert p.source_sensor in p.sensor_data
    assert np.array(p.position_cov).shape == (2, 2) and p.conf_int_2sigma > 0
    assert p.speed == pytest.approx(10.0, abs=1.5) and p.heading == pytest.approx(90.0, abs=10.0)
    assert (p.length, p.width) == pytest.approx((4.4, 2.0), abs=0.05)


def test_the_fuser_id_is_stable_and_differs_between_objects(locmaps):
    fuser = MultiCamFootprintFuser(locmaps)
    ids = []
    for k in range(6):
        dets = {"cam_a": [detection(-8.0 + 0.5 * k, 3.0), detection(-6.0, -12.0)], "cam_b": []}
        ids.append(sorted(p.fuser_id for p in fuser.fuse(frame(locmaps, dets, 100.0 + 0.1 * k))))
    assert len(ids[-1]) == 2 and len(set(ids[-1])) == 2
    assert all(i == ids[-1] for i in ids)


def test_views_of_one_camera_are_joined(locmaps):
    """A car in the overlap of two views of one camera is one road user, with both views in sensor_data."""
    fuser = MultiCamFootprintFuser(locmaps)
    dets = {"cam_a": [detection(-8.0, 3.0, view="az000"), detection(-8.1, 3.1, view="az060")]}
    out = fuser.fuse(frame(locmaps, dets, 100.0))
    assert len(out) == 1
    assert set(out[0].sensor_data) == {"cam_a__az000", "cam_a__az060"}


def test_sensor_data_carries_the_view_box_for_the_tracker(locmaps):
    fuser = MultiCamFootprintFuser(locmaps)
    out = fuser.fuse(frame(locmaps, {"cam_a": [detection(-8.0, 3.0)]}, 100.0))
    data = out[0].sensor_data["cam_a__nadir"]
    assert data["box"] == [300.0, 300.0, 340.0, 330.0]            # the box in the view: what the tracker follows
    assert len(data["box_fisheye"]) == 4
    assert len(data["corners_latlon"]) == 4


def test_low_scores_and_unlocalized_detections_are_ignored(locmaps):
    fuser = MultiCamFootprintFuser(locmaps, min_score=0.35)
    weak = detection(-8.0, 3.0, score=0.2)
    lost = detection(-8.0, -5.0)
    buffer = frame(locmaps, {"cam_a": [weak, lost]}, 100.0)
    lost.lat = lost.lon = None
    assert fuser.fuse(buffer) == []


def test_a_far_detection_does_not_start_an_object(locmaps):
    fuser = MultiCamFootprintFuser(locmaps, NEW_MAX_RANGE_M=35.0)
    out = fuser.fuse(frame(locmaps, {"cam_a": [detection(35.0, 30.0)]}, 100.0))      # 54 m from cam_a
    assert out == []


def test_pedestrians_have_no_footprint_size(locmaps):
    fuser = MultiCamFootprintFuser(locmaps)
    out = fuser.fuse(frame(locmaps, {"cam_a": [detection(-8.0, 3.0, class_id=4)]}, 100.0))
    assert len(out) == 1 and int(out[0].category) == 4
    assert out[0].length is None and out[0].width is None


def test_empty_buffer(locmaps):
    fuser = MultiCamFootprintFuser(locmaps)
    assert fuser.fuse({}) == []
    assert fuser.fuse({"cam_a": DetectionResult2D([], 100.0, "fisheye")}) == []


def test_velocity_and_footprint_fields(locmaps):
    """RoadUserPoint.velocity is [east, north] m/s (speed and heading agree with it); footprint is the 4 ground
    corners in lat / lon, and None for a pedestrian."""
    fuser = MultiCamFootprintFuser(locmaps)
    out = []
    for k in range(8):                                            # 10 m/s to the east
        out = fuser.fuse(frame(locmaps, {"cam_a": [detection(1.0 * k, 2.0)], "cam_b": [detection(1.0 * k, 2.0)]}, 100.0 + 0.1 * k))
    p = out[0]
    assert (p.lat, p.lon) == (p.x, p.y)
    assert len(p.velocity) == 2 and p.velocity[0] > 3.0 and abs(p.velocity[1]) < 1.0
    assert p.speed == pytest.approx(np.hypot(*p.velocity))
    assert p.heading == pytest.approx(np.degrees(np.arctan2(p.velocity[0], p.velocity[1])))      # east: 90
    assert np.array(p.footprint).shape == (4, 2)
    ground = np.array([latlon_to_ground(lat, lon) for lat, lon in p.footprint])
    assert np.ptp(ground[:, 0]) == pytest.approx(2.0, abs=0.3) and np.ptp(ground[:, 1]) == pytest.approx(4.4, abs=0.3)
    src = p.sensor_data[p.source_sensor]                         # the source's footprint, moved onto the fused position
    shift = np.array(p.footprint) - np.array(src["corners_latlon"])
    assert np.allclose(shift, [p.x - src["lat"], p.y - src["lon"]], atol=1e-12)
    assert ground.mean(0) == pytest.approx(latlon_to_ground(p.x, p.y), abs=0.05)
    back = RoadUserPoint.from_dict(p.to_dict())
    assert back.velocity == p.velocity and back.footprint == p.footprint

    fuser = MultiCamFootprintFuser(locmaps)
    out = fuser.fuse(frame(locmaps, {"cam_a": [detection(0.0, 2.0, class_id=4)], "cam_b": [detection(0.0, 2.0, class_id=4)]}, 100.0))
    assert out and out[0].footprint is None and out[0].velocity == [0.0, 0.0]
