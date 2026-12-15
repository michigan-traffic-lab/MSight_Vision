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
