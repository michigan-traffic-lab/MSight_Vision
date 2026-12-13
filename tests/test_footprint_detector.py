"""FootprintDetector (whole image, no views): camera description and geometry without a GPU; on the example's data
(marked gpu) it must find in a view, given as a normal camera's image, what the view detector finds there."""
import numpy as np
import pytest

import msight_vision.detector_merger as merger
from msight_vision import FootprintDetector
from msight_vision.detector_footprint import ImageCamera, _Canvas, rotation
from msight_vision.footprint.camera import UprightView
from msight_vision.footprint.geometry import ground_of_view_px


def test_registered_for_merged_detector():
    assert merger.DETECTOR_REGISTRY["FootprintDetector"] is FootprintDetector


def test_rotation_matches_the_views_convention():
    for az, dep in ((0.0, 42.0), (120.0, 42.0), (0.0, 90.0)):
        assert np.allclose(rotation(dep, 0.0, az), UprightView("v", az, dep).R)
    R = rotation(35.0, 10.0, 70.0)
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    assert R[2, 2] == pytest.approx(-np.sin(np.radians(35.0)))                # roll leaves the optical axis alone


def test_camera_from_config():
    cam = ImageCamera.from_config({"width": 1920, "height": 1080, "hfov_deg": 90.0, "depression_deg": 30.0})
    assert cam.model == "pinhole" and (cam.width, cam.height) == (1920, 1080)
    assert np.allclose(cam.K, [[960.0, 0, 960.0], [0, 960.0, 540.0], [0, 0, 1]])
    cam = ImageCamera.from_config({"width": 640, "height": 480, "fx": 500.0, "fy": 510.0, "cx": 300.0, "cy": 250.0,
                                   "R": rotation(40.0).tolist()})
    assert np.allclose(cam.K, [[500.0, 0, 300.0], [0, 510.0, 250.0], [0, 0, 1]])
    with pytest.raises(ValueError):
        ImageCamera.from_config({"width": 640, "height": 480, "depression_deg": 30.0})            # no intrinsics
    with pytest.raises(ValueError):
        ImageCamera.from_config({"width": 640, "height": 480, "fx": 500.0})                       # no orientation
    with pytest.raises(ValueError):
        ImageCamera.from_config({"width": 640, "height": 480, "fx": 500.0, "depression_deg": 30.0, "model": "lidar"})
    with pytest.raises(ValueError):
        ImageCamera.from_config({"width": 640, "height": 480, "fx": 500.0, "R": np.ones((3, 3)).tolist()})


def test_camera_from_a_file(tmp_path):
    p = tmp_path / "cam.yaml"
    p.write_text("model: pinhole\nwidth: 1280\nheight: 720\nfx: 900.0\ndepression_deg: 25.0\n")
    cam = ImageCamera.from_config(p)
    assert cam.K[0, 0] == 900.0 and cam.K[0, 2] == 640.0 and cam.K[1, 2] == 360.0


def test_canvas_keeps_the_ground_geometry():
    """A frame pixel and the canvas pixel it is drawn at see the same ground point."""
    cam = ImageCamera.from_config({"width": 1920, "height": 1080, "fx": 1400.0, "depression_deg": 35.0, "roll_deg": 3.0})
    cv = _Canvas(cam, 640)
    assert (cv.w, cv.h) == (640, 360) and cv.scale == pytest.approx(1 / 3)
    px = np.array([[960.0, 540.0], [300.0, 900.0], [1700.0, 700.0]])
    g_frame = ground_of_view_px(cam.R @ np.linalg.inv(cam.K), px)
    assert np.allclose(ground_of_view_px(cv.M.astype(np.float64), px * cv.scale), g_frame, rtol=1e-4)
    assert g_frame[0] == pytest.approx([0.0, 1 / np.tan(np.radians(35.0))], abs=1e-6)     # the axis: h / tan(depression)
    img = np.zeros((1080, 1920, 3), np.uint8)
    canvas = cv.render(img)
    assert canvas.shape == (640, 640, 3) and canvas[:360].max() == 0 and canvas[360:].min() == 114


def test_argument_checks():
    import torch
    cams = {"cam": {"width": 640, "height": 480, "fx": 500.0, "depression_deg": 30.0}}
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            FootprintDetector(ckpt_path="missing.pt", cameras=cams)
        return
    with pytest.raises(ValueError):
        FootprintDetector(ckpt_path="missing.pt", cameras={})
    with pytest.raises(ValueError):
        FootprintDetector(cameras=cams)
    with pytest.raises(FileNotFoundError):
        FootprintDetector(model_path="missing.pt", cameras=cams)
    with pytest.raises(NotImplementedError):                                   # the raw fisheye frame: reserved
        FootprintDetector(ckpt_path="missing.pt", cameras={"cam": {**cams["cam"], "model": "fisheye"}})


@pytest.mark.gpu
def test_a_view_as_a_normal_camera_gives_the_view_detectors_result():
    import cv2
    import yaml
    torch = pytest.importorskip("torch")
    from test_fisheye_example import EXAMPLE
    from msight_vision import YoloViewFootprintDetector
    from msight_vision.footprint.camera import ViewCamera, layout, load_model_json
    cfg_path = EXAMPLE / "config.yaml"
    if not torch.cuda.is_available() or not cfg_path.is_file():
        pytest.skip("no CUDA GPU or no example")
    params = yaml.safe_load(cfg_path.read_text())["model_config"][0]["params"]
    sensor = sorted(params["cameras"])[0]
    ckpt, calib = EXAMPLE / params["ckpt_path"], EXAMPLE / params["cameras"][sensor]
    frames = sorted((EXAMPLE / "sample_data" / sensor).glob("*.jpg"))
    if not (ckpt.is_file() and calib.is_file() and frames):
        pytest.skip("example files not found")
    views = {v.name: v for v in layout()}
    fis = YoloViewFootprintDetector(ckpt_path=ckpt, cameras={sensor: calib}, weights_dir=EXAMPLE / "models", merge_radius_m=None)
    det = FootprintDetector(ckpt_path=ckpt, weights_dir=EXAMPLE / "models",
                            cameras={n: ImageCamera(640, 640, v.K, v.R) for n, v in views.items()})
    img = cv2.imread(str(frames[60]))
    ref = fis.detect(img, 0.0, "fisheye", sensor).object_list
    assert ref
    cam = load_model_json(calib)
    for name in {o.view for o in ref}:
        vc = ViewCamera(cam, views[name])
        got = det.detect(vc.render(img), 0.0, "camera", name).object_list
        for o in (o for o in ref if o.view == name):
            p = vc.fisheye_to_view([o.pixel_bottom_center])[0][0]
            near = [g for g in got if g.class_id == o.class_id and np.hypot(*(np.array(g.pixel_bottom_center) - p)) < 1.0]
            assert near, f"{name}: {o.family} at {p} not found"
            assert near[0].view is None and near[0].valid == pytest.approx(o.valid, abs=0.01)
            assert np.allclose(near[0].box, o.box_view, atol=1.0)
