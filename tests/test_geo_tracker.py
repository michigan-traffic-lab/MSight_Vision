import numpy as np
import pytest
from msight_base import RoadUserPoint

from conftest import ground_to_latlon, latlon_to_ground
from msight_vision import GeoTracker
from msight_vision.base import TrackerBase

PRODUCTION = dict(min_hits=5, confirmation_window=8, max_lost_seconds=2.2, use_filtered_position=True,
                  raw_box_shrink_ratio=1 / 3, vru_categories=[4, 5, 6], vehicle_max_speed=20.0,
                  vehicle_acceleration_noise=3.0, vehicle_initial_speed=4.0)


def point(east, north, category=0, confidence=0.9, box=None):
    lat, lon = ground_to_latlon(east, north)
    sensor_data = {"cam_a__nadir": {"box": box}} if box is not None else {}
    return RoadUserPoint(x=lat, y=lon, category=category, confidence=confidence, sensor_data=sensor_data)


def run(tracker, positions_per_frame, dt=0.1, t0=1000.0, **kw):
    """positions_per_frame: per frame a list of (east, north) -> per frame the tracker's output."""
    return [tracker.track([point(e, n, **kw) for e, n in positions], timestamp=t0 + k * dt)
            for k, positions in enumerate(positions_per_frame)]


def test_inherits_the_tracker_base_and_takes_capture_times():
    assert issubclass(GeoTracker, TrackerBase)
    assert GeoTracker.uses_timestamps is True


def test_a_track_is_published_after_min_hits_and_keeps_its_id():
    out = run(GeoTracker(**PRODUCTION), [[(0.5 * k, 0.0)] for k in range(20)])     # 5 m/s
    assert [len(o) for o in out[:4]] == [0, 0, 0, 0]
    assert all(len(o) == 1 for o in out[4:])
    assert len({o[0].traj_id for o in out[4:]}) == 1
    assert isinstance(out[4][0], RoadUserPoint)


def test_filtered_position_follows_the_object():
    out = run(GeoTracker(**PRODUCTION), [[(0.5 * k, 0.0)] for k in range(30)])
    e, n = latlon_to_ground(out[-1][0].x, out[-1][0].y)
    assert (e, n) == pytest.approx((0.5 * 29, 0.0), abs=0.3)


def test_two_objects_get_two_ids():
    frames = [[(0.5 * k, 0.0), (0.5 * k, 20.0)] for k in range(15)]
    out = run(GeoTracker(**PRODUCTION), frames)
    assert len(out[-1]) == 2
    assert len({p.traj_id for p in out[-1]}) == 2


def test_a_short_gap_keeps_the_id_and_a_long_one_ends_the_track():
    tracker = GeoTracker(**PRODUCTION)
    seen = lambda k: [(0.5 * k, 0.0)]
    out = run(tracker, [seen(k) for k in range(10)] + [[]] * 10 + [seen(k) for k in range(20, 30)])     # 1 s missed
    assert out[9][0].traj_id == out[-1][0].traj_id
    tracker = GeoTracker(**PRODUCTION)
    out = run(tracker, [seen(k) for k in range(10)] + [[]] * 30 + [seen(k) for k in range(40, 50)])     # 3 s missed
    assert out[-1] and out[-1][0].traj_id != out[9][0].traj_id


def test_a_pedestrian_never_continues_a_vehicle_track():
    tracker = GeoTracker(**PRODUCTION)
    run(tracker, [[(0.0, 0.0)] for _ in range(10)], category=0)
    vehicle_id = tracker.tracks[0].id
    out = [tracker.track([point(0.0, 0.0, category=4)], timestamp=1001.0 + 0.1 * k) for k in range(10)]
    assert all(p.traj_id != str(vehicle_id) for o in out for p in o)


def test_a_far_jump_is_not_matched():
    tracker = GeoTracker(**PRODUCTION)
    out = run(tracker, [[(0.0, 0.0)] for _ in range(10)] + [[(60.0, 0.0)] for _ in range(10)])
    assert out[9][0].traj_id != out[-1][0].traj_id


def test_low_scores_continue_a_track_but_do_not_start_one():
    tracker = GeoTracker(**PRODUCTION)
    assert all(o == [] for o in run(tracker, [[(0.0, 0.0)] for _ in range(12)], confidence=0.2))
    tracker = GeoTracker(**PRODUCTION)
    run(tracker, [[(0.0, 0.0)] for _ in range(8)])
    later = [tracker.track([point(0.0, 0.0, confidence=0.2)], timestamp=1000.8 + 0.1 * k) for k in range(5)]
    assert all(len(o) == 1 for o in later)


def test_new_options_default_to_the_former_behaviour():
    tracker = GeoTracker(min_hits=3)
    assert tracker.confirmation_window == 5                      # 2 * min_hits - 1
    assert tracker.initial_speed == tracker.speed                # a new track's speed uncertainty: the max speed
    tracker = GeoTracker(min_hits=5, confirmation_window=8, vehicle_initial_speed=4.0)
    assert tracker.confirmation_window == 8
    assert tracker.initial_speed[False] == 4.0 and tracker.initial_speed[True] == tracker.speed[True]


def test_confirmation_survives_misses_within_the_window():
    tracker = GeoTracker(**PRODUCTION)                           # 5 hits within 8 calls
    pattern = [1, 1, 0, 1, 0, 1, 1, 1]
    out = [tracker.track([point(0.0, 0.0)] if hit else [], timestamp=1000.0 + 0.1 * k) for k, hit in enumerate(pattern)]
    assert [len(o) for o in out] == [0, 0, 0, 0, 0, 0, 1, 1]


def test_image_boxes_are_read_from_sensor_data():
    """Four-value and eight-value (four corners) boxes are both accepted."""
    for box in ([100.0, 100.0, 140.0, 130.0], [100.0, 100.0, 140.0, 100.0, 140.0, 130.0, 100.0, 130.0]):
        tracker = GeoTracker(**PRODUCTION)
        out = [tracker.track([point(0.5 * k, 0.0, box=[v + 2.0 * k for v in box])], timestamp=1000.0 + 0.1 * k)
               for k in range(10)]
        assert len(out[-1]) == 1


def test_the_footprint_moves_with_the_filtered_position():
    from msight_base import RoadUserPoint
    from msight_vision import GeoTracker
    from conftest import ground_to_latlon
    tracker = GeoTracker(min_hits=1, use_filtered_position=True)
    out = []
    for k, jitter in enumerate((0.0, 0.8, -0.8, 0.8)):          # a noisy standing car: the filter smooths it
        lat, lon = ground_to_latlon(jitter, 0.0)
        fp = [[lat + a, lon + b] for a, b in ((-1e-5, -1e-5), (1e-5, -1e-5), (1e-5, 1e-5), (-1e-5, 1e-5))]
        p = RoadUserPoint(x=lat, y=lon, category=0, confidence=0.9, sensor_data={}, footprint=fp)
        out = tracker.track([p], timestamp=100.0 + 0.1 * k)
    p = out[0]
    assert (p.x, p.y) != (lat, lon) and (p.lat, p.lon) == (p.x, p.y)       # filtered, lat / lon with it
    centre = [sum(c[0] for c in p.footprint) / 4, sum(c[1] for c in p.footprint) / 4]
    assert centre == [__import__("pytest").approx(p.x, abs=1e-9), __import__("pytest").approx(p.y, abs=1e-9)]
