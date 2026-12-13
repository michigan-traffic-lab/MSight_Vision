import numpy as np
import pytest

from conftest import RES_M, SIZE, ground_to_latlon, latlon_to_ground, make_locmap, pixel_of
from msight_vision import HashLocalizer, LocmapLocalizer
from msight_vision.base import DetectedFootprint2D, DetectionResult2D
from msight_vision.localizer import LocalizerBase


def detection(east, north, **kw):
    x, y = pixel_of(east, north)
    values = dict(box=[x - 5, y - 5, x + 5, y + 5], class_id=0, score=0.9, pixel_bottom_center=[x, y],
                  family="vehicle", valid=0.9, view="nadir", cov_g=[[0.001, 0.0], [0.0, 0.001]])
    values.update(kw)
    return DetectedFootprint2D(**values)


def test_inherits_the_localizer_base():
    assert issubclass(LocmapLocalizer, LocalizerBase)


def test_accepts_a_path_or_loaded_arrays(locmaps):
    a = LocmapLocalizer(locmaps["cam_a"])
    b = LocmapLocalizer(make_locmap(-10.0, 0.0))
    assert np.array_equal(a.lat_map, b.lat_map)


def test_lookup_is_bilinear_between_pixels():
    loc = LocmapLocalizer(make_locmap(0.0, 0.0))
    east, north = 3.1, -7.3                         # not on a pixel centre
    lat, lon, ok, _, _ = loc.lookup([pixel_of(east, north)])
    assert ok[0]
    e, n = latlon_to_ground(lat[0], lon[0])
    assert (e, n) == pytest.approx((east, north), abs=1e-6)
    # HashLocalizer truncates to a whole pixel: up to one pixel step off
    whole = DetectionResult2D([detection(east, north)], 0.0, "fisheye")
    HashLocalizer(loc.lat_map, loc.lon_map).localize(whole)
    e2, n2 = latlon_to_ground(whole.object_list[0].lat, whole.object_list[0].lon)
    assert 1e-3 < np.hypot(e2 - east, n2 - north) <= RES_M * np.sqrt(2)


def test_points_off_the_map_are_not_localized():
    m = make_locmap(0.0, 0.0)
    m["x_map"][:50], m["y_map"][:50] = -np.inf, -np.inf          # the top rows see no ground
    loc = LocmapLocalizer(m)
    inside, masked = detection(0.0, 0.0), detection(0.0, 45.0)
    outside = detection(0.0, 0.0, pixel_bottom_center=[SIZE + 10.0, 5.0])
    nan = detection(0.0, 0.0, pixel_bottom_center=[float("nan"), 5.0])
    result = loc.localize(DetectionResult2D([inside, masked, outside, nan], 0.0, "fisheye"))
    assert result.object_list[0].lat is not None
    for obj in result.object_list[1:]:
        assert obj.lat is None and obj.lon is None


def test_covariance_formula():
    m = make_locmap(0.0, 0.0)
    loc = LocmapLocalizer(m)
    obj = detection(12.0, 16.0)                     # 20 m from the camera
    loc.localize(DetectionResult2D([obj], 0.0, "fisheye"))
    expected = 8.0 ** 2 * np.array(obj.cov_g) + ((1.8 * RES_M) ** 2 + (0.02 * 20.0) ** 2 + 0.3 ** 2) * np.eye(2)
    assert np.allclose(obj.cov, expected, atol=1e-4)
    assert isinstance(obj.lat, float) and isinstance(obj.lon, float)


def test_no_covariance_without_the_calibration_layers():
    m = make_locmap(0.0, 0.0)
    loc = LocmapLocalizer({"x_map": m["x_map"], "y_map": m["y_map"]})
    obj = detection(1.0, 1.0)
    loc.localize(DetectionResult2D([obj], 0.0, "fisheye"))
    assert obj.lat is not None and obj.cov is None


def test_vehicle_corners_are_localized_and_pedestrian_heads_are_not():
    loc = LocmapLocalizer(make_locmap(0.0, 0.0))
    ground = [(-1.0, -2.0), (1.0, -2.0), (1.0, 2.0), (-1.0, 2.0)]
    car = detection(0.0, 0.0, corners=[list(pixel_of(e, n)) for e, n in ground])
    ped = detection(5.0, 5.0, class_id=4, family="pedestrian", corners=[list(pixel_of(5.0, 6.0))])
    loc.localize(DetectionResult2D([car, ped], 0.0, "fisheye"))
    assert ped.corners_latlon is None
    for (lat, lon), (e, n) in zip(car.corners_latlon, ground):
        assert latlon_to_ground(lat, lon) == pytest.approx((e, n), abs=1e-6)


def test_empty_result():
    loc = LocmapLocalizer(make_locmap(0.0, 0.0))
    assert loc.localize(DetectionResult2D([], 0.0, "fisheye")).object_list == []
