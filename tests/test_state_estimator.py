"""FiniteDifferenceStateEstimator: heading convention (0 = north, 90 = east, clockwise) and when a new heading is
trusted (min_heading_speed, dist_threshold)."""
import numpy as np
import pytest
from msight_base import RoadUserPoint

from msight_vision import FiniteDifferenceStateEstimator

LAT0, LON0 = 42.300941, -83.698649
M_PER_DEG_LAT = 111_085.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))


def run(positions_m, start_heading=None, **kwargs):
    """Feed one track (north, east metres per frame) through the estimator; return (heading, speed) per frame."""
    est = FiniteDifferenceStateEstimator(frame_rate=10, frame_interval=4, **kwargs)
    out = []
    for i, (n, e) in enumerate(positions_m):
        p = RoadUserPoint(x=LAT0 + n / M_PER_DEG_LAT, y=LON0 + e / M_PER_DEG_LON, heading=start_heading)
        p.traj_id = 1
        p.timestamp = i / 10
        est.estimate([p])
        out.append((p.heading, p.speed))
    return out


@pytest.mark.parametrize("direction, expected", [((1, 0), 0), ((0, 1), 90), ((-1, 0), 180), ((0, -1), -90),
                                                 ((1, 1), 45)])
def test_heading_convention(direction, expected):
    v = 5.0 / np.hypot(*direction)                       # 5 m/s along the direction
    heading, speed = run([(direction[0] * v * i / 10, direction[1] * v * i / 10) for i in range(10)])[-1]
    assert heading == pytest.approx(expected, abs=0.5)
    assert speed == pytest.approx(5.0, rel=0.02)


def test_standing_object_keeps_heading_instead_of_jitter():
    rng = np.random.default_rng(0)
    track = [(i * 1.0, 0.0) for i in range(10)]          # drives north at 10 m/s, then stops with 5 cm jitter
    track += [(9.0 + rng.normal(0, 0.05), rng.normal(0, 0.05)) for _ in range(30)]
    out = run(track)
    assert out[9][0] == pytest.approx(0, abs=0.5)
    arrival = out[15][0]                                 # last heading while the window still held movement
    assert arrival == pytest.approx(0, abs=5)
    for heading, speed in out[16:]:                      # all window points standing
        assert speed < 0.5
        assert heading == arrival                        # kept, not recomputed from jitter


def test_min_heading_speed_zero_restores_old_behavior():
    rng = np.random.default_rng(1)
    track = [(rng.normal(0, 0.05), rng.normal(0, 0.05)) for _ in range(30)]
    headings = {round(h) for h, _ in run(track, min_heading_speed=0.0)[5:]}
    assert len(headings) > 3                             # jitter directions: random


def test_fast_vehicle_gets_heading_within_dist_threshold():
    out = run([(0.0, 2.0 * i) for i in range(10)], dist_threshold=15)    # 20 m/s east: 8 m in 0.4 s
    assert out[-1][0] == pytest.approx(90, abs=0.5)


def test_jump_beyond_dist_threshold_keeps_previous_heading():
    track = [(i * 0.5, 0.0) for i in range(10)] + [(4.5, 30.0)]          # 5 m/s north, then a 30 m jump east
    out = run(track, dist_threshold=15)
    assert out[-1][0] == pytest.approx(out[-2][0])


# ---- heading from the footprint's long axis (use_footprint_heading) ----

def box(n, e, axis_deg, length=4.5, width=1.8, start=0):
    """4 [lat, lon] corners of a length x width box centred (n, e) metres from the origin, long axis axis_deg
    clockwise from north; start rotates which corner comes first (the order has no fixed start)."""
    a = np.radians(axis_deg)
    along, across = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    pts = [(+length / 2, +width / 2), (+length / 2, -width / 2), (-length / 2, -width / 2), (-length / 2, +width / 2)]
    pts = pts[start:] + pts[:start]
    return [[LAT0 + (n + l * along[0] + w * across[0]) / M_PER_DEG_LAT,
             LON0 + (e + l * along[1] + w * across[1]) / M_PER_DEG_LON] for l, w in pts]


def run_boxes(frames, **kwargs):
    """frames: (north, east, axis_deg or None[, box kwargs]) per frame -> heading per frame."""
    est = FiniteDifferenceStateEstimator(frame_rate=10, frame_interval=4, use_footprint_heading=True, **kwargs)
    out = []
    for i, (n, e, axis, *more) in enumerate(frames):
        fp = None if axis is None else box(n, e, axis, **(more[0] if more else {}))
        p = RoadUserPoint(x=LAT0 + n / M_PER_DEG_LAT, y=LON0 + e / M_PER_DEG_LON, footprint=fp)
        p.traj_id = 1
        p.timestamp = i / 10
        est.estimate([p])
        out.append(p.heading)
    return out


def near(h, expected, tol=0.5):
    return h is not None and abs((h - expected + 180) % 360 - 180) < tol


@pytest.mark.parametrize("start", [0, 1, 2, 3])
def test_footprint_gives_the_angle_and_movement_the_end(start):
    # moving east-north-east at 80 degrees by position (noisy direction), body axis at 90 / 270
    frames = [(0.5 * i * np.cos(np.radians(80)), 0.5 * i * np.sin(np.radians(80)), 270, {"start": start})
              for i in range(10)]
    assert near(run_boxes(frames)[-1], 90)
    frames = [(-n, -e, a, k) for n, e, a, k in frames]             # the other way: the other end of the same axis
    assert near(run_boxes(frames)[-1], -90)


def test_footprint_heading_follows_the_body_while_standing():
    # drives north, stops, and the footprint then shows the body at 20 degrees: the heading follows it, same end
    frames = [(0.5 * i, 0, 0) for i in range(10)] + [(4.5, 0, 20)] * 6
    h = run_boxes(frames)
    assert near(h[9], 0) and near(h[-1], 20)
    frames = [(-0.5 * i, 0, 0) for i in range(10)] + [(-4.5, 0, 20)] * 6     # arrived heading south
    assert near(run_boxes(frames)[-1], -160)


def test_no_heading_for_a_parked_car_that_never_moved():
    assert run_boxes([(0, 0, 30)] * 8) == [None] * 8


def test_square_footprint_is_not_used():
    frames = [(0.5 * i, 0, 60, {"length": 2.0, "width": 1.9}) for i in range(10)]     # moving north
    assert near(run_boxes(frames)[-1], 0)


def test_without_footprint_or_switch_nothing_changes():
    frames = [(0.5 * i, 0, None) for i in range(10)]
    assert near(run_boxes(frames)[-1], 0)
    est = FiniteDifferenceStateEstimator(frame_rate=10, frame_interval=4)             # switch off (default)
    for i in range(10):
        p = RoadUserPoint(x=LAT0 + 0.5 * i / M_PER_DEG_LAT, y=LON0, footprint=box(0.5 * i, 0, 70))
        p.traj_id = 1
        est.estimate([p])
    assert near(p.heading, 0)


def test_upstream_heading_picks_the_end_on_the_first_frame():
    est = FiniteDifferenceStateEstimator(use_footprint_heading=True)
    p = RoadUserPoint(x=LAT0, y=LON0, heading=-100, footprint=box(0, 0, 90))
    p.traj_id = 1
    est.estimate([p])
    assert near(p.heading, -90)
