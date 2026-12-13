import numpy as np
import pytest

import msight_vision.detector_merger as merger
from msight_vision import YoloViewFootprintDetector, MergedDetector
from msight_vision.base import DetectedObject2D, DetectionResult2D, ImageDetector2DBase


def obj(class_id):
    return DetectedObject2D(box=[0, 0, 10, 10], class_id=class_id, score=0.9, pixel_bottom_center=[5, 5])


class ListDetector(ImageDetector2DBase):
    """Returns its objects as a list, as the YOLO detectors do."""
    def __init__(self, model_path=None, device="cpu", class_ids=(0, 4)):
        self.model_path, self.device, self.ids = model_path, device, class_ids

    def detect(self, image, timestamp, sensor_type, sensor_name):
        return [obj(c) for c in self.ids]


class ResultDetector(ListDetector):
    """Returns a DetectionResult2D, as the fisheye view detector does."""
    def detect(self, image, timestamp, sensor_type, sensor_name):
        return DetectionResult2D(super().detect(image, timestamp, sensor_type, sensor_name), timestamp, sensor_type)


@pytest.fixture
def registry(monkeypatch):
    monkeypatch.setitem(merger.DETECTOR_REGISTRY, "ListDetector", ListDetector)
    monkeypatch.setitem(merger.DETECTOR_REGISTRY, "ResultDetector", ResultDetector)


def test_the_footprint_detectors_are_registered():
    from msight_vision.detector_footprint import FOOTPRINT_DETECTORS, FootprintDetector, ViewFootprintDetector
    assert len(FOOTPRINT_DETECTORS) == 10
    for name, cls in FOOTPRINT_DETECTORS.items():
        assert merger.DETECTOR_REGISTRY[name] is cls
        assert issubclass(cls, ImageDetector2DBase)
        if "Fisheye" in name:                      # the raw-fisheye network: its own class family
            continue
        assert issubclass(cls, FootprintDetector)
        assert issubclass(cls, ViewFootprintDetector) == ("View" in name)
        want = "yolo" if "Yolo" in name else "rtdetr" if "RTDETR" in name else "rfdetr" if "RFDETR" in name else None
        assert cls.NETWORK == want


def test_network_of_a_checkpoint():
    from msight_vision.detector_footprint import network_of
    assert network_of({"weights": "weights/yolo26x.pt"}) == "yolo"
    assert network_of({"weights": "D:/w/yolo11x.pt", "family": "yolo"}) == "yolo"
    assert network_of({"weights": "/w/rtdetr-l.pt", "family": "yolo"}) == "rtdetr"
    assert network_of({"weights": "weights/yolo26x.pt", "family": "rfdetr"}) == "rfdetr"
    assert network_of({}) == "yolo"


@pytest.mark.parametrize("kind", ["ListDetector", "ResultDetector"])
def test_both_return_types_are_accepted(registry, kind):
    det = MergedDetector([{"type": kind, "class_ids": "all", "params": {"ckpt_path": "m.pt"}}], device="cpu")
    out = det.detect(np.zeros((4, 4, 3), np.uint8), 1.0, "fisheye", "cam")
    assert isinstance(out, DetectionResult2D)
    assert [o.class_id for o in out.object_list] == [0, 4]


def test_each_detector_keeps_only_its_classes(registry):
    det = MergedDetector([{"type": "ListDetector", "class_ids": [0], "params": {}},
                          {"type": "ResultDetector", "class_ids": [4], "params": {}}])
    out = det.detect(np.zeros((4, 4, 3), np.uint8), 1.0, "fisheye", "cam")
    assert sorted(o.class_id for o in out.object_list) == [0, 4]


def test_fisheye_view_detector_argument_checks():
    """Errors that must come before any weight is loaded (also on a machine without a GPU: then that is the error)."""
    import torch
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            YoloViewFootprintDetector(ckpt_path="missing.pt", cameras={"cam": "model.json"})
        return
    with pytest.raises(ValueError):
        YoloViewFootprintDetector(ckpt_path="missing.pt", cameras={"cam": "model.json"}, backend="onnx")
    with pytest.raises(ValueError):
        YoloViewFootprintDetector(ckpt_path="missing.pt", cameras={})
    with pytest.raises(ValueError):
        YoloViewFootprintDetector(cameras={"cam": "model.json"})                    # neither ckpt_path nor model_path
    with pytest.raises(FileNotFoundError):
        YoloViewFootprintDetector(model_path="missing.pt", cameras={"cam": "model.json"})
