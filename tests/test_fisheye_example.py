"""End-to-end checks on the example's data (examples/fisheye_view): skipped when the GPU, the weights, the
calibration or the sample images are not there. Another folder can be given with MSIGHT_FISHEYE_EXAMPLE_DIR."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

EXAMPLE = Path(os.environ.get("MSIGHT_FISHEYE_EXAMPLE_DIR", Path(__file__).resolve().parents[1] / "examples" / "fisheye_view"))
pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def example():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    cfg_path = EXAMPLE / "config.yaml"
    if not cfg_path.is_file():
        pytest.skip(f"{cfg_path} not found")
    cfg = yaml.safe_load(cfg_path.read_text())
    params = dict(cfg["model_config"][0]["params"])
    needed = [params["ckpt_path"], *params["cameras"].values(), *cfg["loc_maps"].values(), cfg["data_path"]]
    missing = [p for p in needed if not (EXAMPLE / p).exists()]
    if missing:
        pytest.skip(f"example files not found: {missing}")
    from msight_vision import YoloViewFootprintDetector, LocmapLocalizer
    params["ckpt_path"] = EXAMPLE / params["ckpt_path"]
    params["weights_dir"] = EXAMPLE / params.get("weights_dir", "models")
    params["cameras"] = {s: EXAMPLE / p for s, p in params["cameras"].items()}
    detector = YoloViewFootprintDetector(**params)
    loc_maps = {s: EXAMPLE / p for s, p in cfg["loc_maps"].items()}
    localizers = {s: LocmapLocalizer(p) for s, p in loc_maps.items()}
    frames = {s: sorted((EXAMPLE / cfg["data_path"] / s).glob("*.jpg")) for s in loc_maps}
    return dict(cfg=cfg, detector=detector, localizers=localizers, loc_maps=loc_maps, frames=frames)


def test_detector_output_on_a_sample_frame(example):
    from msight_vision.base import DetectedFootprint2D, DetectionResult2D
    sensor = sorted(example["frames"])[0]
    img = cv2.imread(str(example["frames"][sensor][60]))
    result = example["detector"].detect(img, 100.0, "fisheye", sensor)
    assert isinstance(result, DetectionResult2D) and result.timestamp == 100.0
    assert len(result.object_list) >= 1                              # the pedestrian is in every sample frame
    h, w = img.shape[:2]
    for o in result.object_list:
        assert isinstance(o, DetectedFootprint2D)
        assert o.family in ("vehicle", "pedestrian", "two_wheeler") and o.class_id in (0, 4, 5)
        assert 0.35 <= o.score <= 1.0 and 0.5 <= o.valid <= 1.0
        assert len(o.box) == 4 and len(o.box_view) == 4
        assert 0 <= o.pixel_bottom_center[0] < w and 0 <= o.pixel_bottom_center[1] < h
        assert len(o.corners) == (1 if o.family == "pedestrian" else 4)
        assert np.array(o.cov_g).shape == (2, 2)
    again = example["detector"].detect(img, 100.0, "fisheye", sensor)
    assert [o.to_dict() for o in again.object_list] == [o.to_dict() for o in result.object_list]     # deterministic


def test_detector_rejects_other_cameras_and_frame_sizes(example):
    sensor = sorted(example["frames"])[0]
    with pytest.raises(ValueError):
        example["detector"].detect(np.zeros((100, 100, 3), np.uint8), 0.0, "fisheye", sensor)
    with pytest.raises((KeyError, ValueError)):
        example["detector"].detect(np.zeros((960, 1280, 3), np.uint8), 0.0, "fisheye", "not_a_camera")


def test_a_blank_frame_gives_no_detections(example):
    sensor = sorted(example["frames"])[0]
    img = cv2.imread(str(example["frames"][sensor][0]))
    assert example["detector"].detect(np.zeros_like(img), 0.0, "fisheye", sensor).object_list == []


def test_pipeline_tracks_the_pedestrian_across_both_cameras(example):
    """Detector -> localizer -> fuser -> tracker over 4 s of the sample: one pedestrian track, seen by both cameras."""
    from msight_vision import GeoTracker, MultiCamFootprintFuser
    cfg = example["cfg"]
    fuser = MultiCamFootprintFuser(example["loc_maps"], min_score=cfg["fuser_config"]["min_score"], **cfg["fuser_config"]["params"])
    tracker = GeoTracker(**cfg["tracker_config"])
    sensors = sorted(example["frames"])
    pedestrian_ids, cameras = [], set()
    for k in range(40):
        buffer = {}
        for s in sensors:
            img = cv2.imread(str(example["frames"][s][k]))
            result = example["detector"].detect(img, 1000.0 + 0.1 * k, "fisheye", s)
            example["localizers"][s].localize(result)
            result.object_list = [o for o in result.object_list if o.lat is not None]
            buffer[s] = result
        tracked = tracker.track(fuser.fuse(buffer), timestamp=1000.0 + 0.1 * k)
        for p in tracked:
            if int(p.category) == 4:
                pedestrian_ids.append(p.traj_id)
                cameras |= {name.split("__")[0] for name in p.sensor_data}
    assert len(pedestrian_ids) >= 30 and len(set(pedestrian_ids)) == 1
    assert cameras == set(sensors)
