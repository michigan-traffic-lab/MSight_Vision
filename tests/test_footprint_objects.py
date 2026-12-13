import json

from msight_vision.base import DetectedFootprint2D, DetectedObject2D, DetectionResult2D


def footprint(**kw):
    values = dict(box=[10.0, 20.0, 50.0, 60.0], class_id=0, score=0.8, pixel_bottom_center=[30.0, 40.0],
                  family="vehicle", valid=0.9, view="az060",
                  corners=[[20.0, 30.0], [40.0, 30.0], [40.0, 50.0], [20.0, 50.0]], box_view=[1.0, 2.0, 3.0, 4.0],
                  cov_g=[[0.01, 0.0], [0.0, 0.02]], lat=42.3, lon=-83.7)
    values.update(kw)
    return DetectedFootprint2D(**values)


def test_is_a_detected_object_2d():
    obj = footprint()
    assert isinstance(obj, DetectedObject2D)
    assert len(obj.box) == 4                       # axis-aligned, as the viewer nodes expect
    assert DetectionResult2D([obj], 1.0, "fisheye").object_list == [obj]


def test_dict_round_trip_keeps_every_field():
    obj = footprint(cov=[[0.2, 0.0], [0.0, 0.3]], corners_latlon=[[42.3, -83.7]] * 4)
    data = json.loads(json.dumps(obj.to_dict()))   # as it travels in a message
    back = DetectedFootprint2D.from_dict(data)
    assert back.to_dict() == obj.to_dict()
    for key in DetectedFootprint2D._EXTRA:
        assert getattr(back, key) == getattr(obj, key)


def test_base_class_can_read_a_footprint_dict():
    """A consumer that only knows DetectedObject2D still gets box, class, score and position."""
    obj = footprint()
    base = DetectedObject2D.from_dict(obj.to_dict())
    assert (base.box, base.class_id, base.score, base.lat, base.lon) == (obj.box, obj.class_id, obj.score, obj.lat, obj.lon)
