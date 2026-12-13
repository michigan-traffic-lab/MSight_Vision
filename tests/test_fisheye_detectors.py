"""The whole-frame fisheye detectors' parts that need no GPU or weights."""
import json

import numpy as np
import pytest

from msight_vision.detector_footprint import FOOTPRINT_DETECTORS
from msight_vision.detector_footprint_fisheye import (CANVAS, FisheyeFootprintDetector, RFDETRFisheyeFootprintDetector,
                                                      fisheye_intrinsics)


def test_fisheye_footprint_detectors_are_selectable_by_the_detection_node():
    assert FOOTPRINT_DETECTORS["FisheyeFootprintDetector"] is FisheyeFootprintDetector
    assert FOOTPRINT_DETECTORS["RFDETRFisheyeFootprintDetector"] is RFDETRFisheyeFootprintDetector
    assert issubclass(RFDETRFisheyeFootprintDetector, FisheyeFootprintDetector) and CANVAS == (1280, 1056)


def test_fisheye_intrinsics_from_a_calibration_file(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"camera": {"width": 1280, "height": 960, "f": 324.5, "cx": 640.2, "cy": 481.0}}))
    assert fisheye_intrinsics(path) == (324.5, 640.2, 481.0)
    assert fisheye_intrinsics({"f": 300, "cx": 1, "cy": 2}) == (300.0, 1.0, 2.0)


def test_fisheye_footprint_detector_checks_its_arguments(tmp_path):
    with pytest.raises(ValueError, match="no cameras"):
        FisheyeFootprintDetector(tmp_path / "x.pt", {})
    with pytest.raises(FileNotFoundError):
        FisheyeFootprintDetector(tmp_path / "missing.pt", {"cam": {"f": 1, "cx": 0, "cy": 0}})
    with pytest.raises(ValueError, match="backend"):
        FisheyeFootprintDetector(tmp_path / "x.pt", {"cam": {"f": 1, "cx": 0, "cy": 0}}, backend="trt")


def test_rfdetr_node_output_options():
    """The RF-DETR node's conversion: class renaming, dropped classes, box-centre ground point for chosen classes."""
    from types import SimpleNamespace
    from msight_vision.msight_core.detection import _sv_detections_to_detection_result2d as convert

    class Detections(SimpleNamespace):
        def __len__(self):
            return len(self.xyxy)
    dets = Detections(xyxy=np.array([[700.0, 380.0, 760.0, 420.0], [700.0, 380.0, 760.0, 420.0], [0.0, 0.0, 10.0, 10.0]]),
                      confidence=np.array([0.9, 0.9, 0.9]), class_id=np.array([0, 1, 7]))
    plain = convert(dets, 1.0, "fisheye", [], 0.5, x0=500.0, y0=400.0).object_list
    assert [o.class_id for o in plain] == [0, 1, 7]                       # unchanged without the options
    assert np.allclose(plain[1].pixel_bottom_center, (700.0, 400.0))      # the box end nearest the image centre
    out = convert(dets, 1.0, "fisheye", [], 0.5, x0=500.0, y0=400.0, class_id_map={0: 4, 1: 0},
                  center_contact_classes={1}).object_list
    assert [o.class_id for o in out] == [4, 0]                            # class 7 is not in the map: dropped
    assert np.allclose(out[0].pixel_bottom_center, (700.0, 400.0))        # VRU: radial ground-contact point
    assert np.allclose(out[1].pixel_bottom_center, (730.0, 400.0))        # vehicle: box centre
