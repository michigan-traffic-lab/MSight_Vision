"""FootprintDetectionNode: detector + locmap localizer in one node, the detector class chosen in the configuration."""
import json
from pathlib import Path

import cv2
import pytest
import yaml
from msight_core.data import DetectionResultsData, ImageData
from msight_core.nodes import NodeConfig

from msight_vision.base import DetectedFootprint2D
from msight_vision.msight_core import FootprintDetectionNode

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "fisheye_view"


def write_config(tmp_path, locmaps, **model):
    site = {"cameras": {name: {"model": f"{name}.json", "locmap": str(path)} for name, path in locmaps.items()}}
    (tmp_path / "site.json").write_text(json.dumps(site))
    path = tmp_path / "detection.yaml"
    path.write_text(yaml.safe_dump({"site": "site.json", "model_config": {"ckpt_path": "missing.pt", **model}}))
    return path


def test_unknown_detector_type_is_refused(no_broker, tmp_path, locmaps):
    with pytest.raises(ValueError, match="model_config.type"):
        FootprintDetectionNode(NodeConfig(), write_config(tmp_path, locmaps, type="YoloDetector"))


def test_unknown_sensor_of_the_site_is_refused(no_broker, tmp_path, locmaps):
    path = write_config(tmp_path, locmaps)
    cfg = yaml.safe_load(path.read_text())
    cfg["sensors"] = ["cam_a", "cam_z"]
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="cam_z"):
        FootprintDetectionNode(NodeConfig(), path)


@pytest.mark.gpu
def test_node_detects_and_localizes_in_one_step(no_broker):
    torch = pytest.importorskip("torch")
    cfg_path = EXAMPLE / "nodes" / "fisheye_view_config.yaml"
    frames = sorted((EXAMPLE / "sample_data" / "gs_mcity_1").glob("*.jpg"))
    if not (torch.cuda.is_available() and cfg_path.is_file() and frames
            and (EXAMPLE / "models" / "footprint_yolo26x_p2_anchor.pt").is_file()):
        pytest.skip("no CUDA GPU or no example data")
    node = FootprintDetectionNode(NodeConfig(), cfg_path)
    assert type(node.detector).__name__ == "YoloViewFootprintDetector" and node.detector.network == "yolo"
    image = cv2.imread(str(frames[60]))
    msg = ImageData.deserialize(ImageData.from_ndarray(image, "gs_mcity_1", capture_timestamp=123.0,
                                                       is_encoded=True).serialize())      # JPEG, as sources send
    out = node.process(msg)
    assert isinstance(out, DetectionResultsData) and out.sensor_name == "gs_mcity_1"
    assert float(out.capture_timestamp) == 123.0
    objects = DetectionResultsData.deserialize(out.serialize()).detection_result.object_list
    assert objects
    for o in objects:                                     # localized here: no localizer node follows
        assert isinstance(o, DetectedFootprint2D)
        assert o.lat is not None and o.lon is not None and len(o.cov) == 2
    msg.sensor_name = "another_camera"
    assert node.process(msg) is None
    # real-time running: a frame older than the limit is skipped, a fresh one is not
    import time
    node.max_frame_age_s = 0.5
    old = ImageData.from_ndarray(image, "gs_mcity_1", capture_timestamp=124.0, creation_timestamp=time.time() - 2.0,
                                 is_encoded=True)
    assert node.process(old) is None and node.n_skipped == 1
    fresh = ImageData.from_ndarray(image, "gs_mcity_1", capture_timestamp=125.0, creation_timestamp=time.time(),
                                   is_encoded=True)
    assert node.process(fresh) is not None and node.n_skipped == 1
