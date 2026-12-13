"""Footprint detectors: the footprint network on camera images, every road user as a DetectedFootprint2D (ground
contact point, footprint corners, contact covariance, probability of a real road user).

    FootprintDetector                 the base class: checkpoint, thresholds, TensorRT, and detection on the whole
      |                               frame of a camera described by its intrinsics and orientation (no views)
      |-- YoloFootprintDetector       ... with a YOLO image network (YOLO26, YOLO11)
      |-- RTDETRFootprintDetector     ... with RT-DETR's image network
      |-- RFDETRFootprintDetector     ... with RF-DETR's encoder
      `-- ViewFootprintDetector       fisheye cameras: each frame is cut into upright pinhole views (a ring of 6 + one
            |                         straight down, footprint/camera.py), all views go through the network as a batch
            |-- YoloViewFootprintDetector
            |-- RTDETRViewFootprintDetector
            `-- RFDETRViewFootprintDetector

The image network is part of the checkpoint; a class named after a network refuses a checkpoint of another one, the
two generic classes take any. All need an NVIDIA GPU.

A camera of the whole-frame detectors (FootprintDetector and its Yolo / RTDETR / RFDETR classes), a dict or a .yaml /
.json file holding one:

    cam_north:
      model: pinhole            # a normal camera (the usual case)
      width: 1920
      height: 1080
      fx: 1400.0                # or hfov_deg; fy defaults to fx, cx / cy to the image centre; or K: 3 x 3
      depression_deg: 35.0      # how far the optical axis looks below the horizon (90 = straight down)
      roll_deg: 0.0             # optional; or R: 3 x 3, camera (x right, y down, z forward) -> east / north / up

The network needs this for its geometry features (how far a box is on the ground, how steeply it is seen).
model: fisheye (the raw fisheye frame, equidistant model) is reserved: it needs the network's fisheye geometry and
weights trained on raw fisheye frames, which this package does not hold yet; use a ViewFootprintDetector for fisheye
cameras. A camera of the view detectors is its fisheye calibration model.json.
"""
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

from .base import DetectedFootprint2D, DetectionResult2D, ImageDetector2DBase
from .footprint.camera import FisheyeCamera, layout, load_model_json

# class_id given to each family unless the configuration says otherwise (msight_base.RoadUserCategory values)
DEFAULT_CLASS_IDS = {"vehicle": 0, "pedestrian": 4, "two_wheeler": 5}
# Views of one camera overlap, so a road user can be found in two or three of them. Detections of the same group
# (vehicles; pedestrians and two-wheelers together) closer than this on the ground are one road user: the radii of the
# detector's evaluation protocol.
DEFAULT_MERGE_RADIUS_M = {"vehicle": 1.5, "vru": 0.7}
_BOX_EDGE_SAMPLES = 5         # points per side when a view box is carried to the fisheye image
CAMERA_MODELS = ("pinhole", "fisheye")
NETWORKS = ("yolo", "rtdetr", "rfdetr")


def network_of(ckpt_args: dict) -> str:
    """The image network family of a checkpoint (from its training arguments): yolo, rtdetr or rfdetr."""
    if ckpt_args.get("family") == "rfdetr":
        return "rfdetr"
    return "rtdetr" if "rtdetr" in Path(str(ckpt_args.get("weights", ""))).name.lower() else "yolo"


@dataclass
class ImageCamera:
    """A camera as the detector needs it: image size, intrinsics K, and R (camera x right / y down / z forward ->
    world east / north / up; only its relation to gravity matters to the network)."""
    width: int
    height: int
    K: np.ndarray
    R: np.ndarray
    model: str = "pinhole"

    @classmethod
    def from_config(cls, cfg: Union[dict, str, Path, "ImageCamera"]) -> "ImageCamera":
        if isinstance(cfg, ImageCamera):
            return cfg
        if not isinstance(cfg, dict):
            text = Path(cfg).read_text()
            if str(cfg).lower().endswith(".json"):
                cfg = json.loads(text)
            else:
                import yaml
                cfg = yaml.safe_load(text)
        model = cfg.get("model", "pinhole")
        if model not in CAMERA_MODELS:
            raise ValueError(f"camera model must be one of {CAMERA_MODELS}, not {model!r}")
        width, height = int(cfg["width"]), int(cfg["height"])
        if "K" in cfg:
            K = np.asarray(cfg["K"], float).reshape(3, 3)
        else:
            if "fx" in cfg:
                fx = float(cfg["fx"])
            elif "hfov_deg" in cfg:
                fx = (width / 2) / np.tan(np.radians(float(cfg["hfov_deg"])) / 2)
            else:
                raise ValueError("camera intrinsics: give K, fx or hfov_deg")
            K = np.array([[fx, 0.0, float(cfg.get("cx", width / 2))],
                          [0.0, float(cfg.get("fy", fx)), float(cfg.get("cy", height / 2))], [0.0, 0.0, 1.0]])
        if "R" in cfg:
            R = np.asarray(cfg["R"], float).reshape(3, 3)
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-4):
                raise ValueError("camera R is not a rotation matrix")
        elif "depression_deg" in cfg:
            R = rotation(float(cfg["depression_deg"]), float(cfg.get("roll_deg", 0.0)), float(cfg.get("azimuth_deg", 0.0)))
        else:
            raise ValueError("camera orientation: give depression_deg (and optionally roll_deg) or R")
        return cls(width, height, K, R, model)


def rotation(depression_deg: float, roll_deg: float = 0.0, azimuth_deg: float = 0.0) -> np.ndarray:
    """Camera (x right, y down, z forward) -> world east / north / up, for an optical axis `depression_deg` below the
    horizon toward compass azimuth `azimuth_deg`, rolled `roll_deg` clockwise about it."""
    a, d, r = np.radians(azimuth_deg), np.radians(depression_deg), np.radians(roll_deg)
    z = np.array([np.cos(d) * np.sin(a), np.cos(d) * np.cos(a), -np.sin(d)])
    x = np.array([np.cos(a), -np.sin(a), 0.0])
    R = np.stack([x, np.cross(z, x), z], axis=1)
    roll = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
    return R @ roll


class _Canvas:
    """How one camera's frame sits in the network's square input: scaled to fit, top-left, padded right / bottom."""

    def __init__(self, cam: ImageCamera, size: int):
        self.cam, self.size = cam, size
        self.scale = size / max(cam.width, cam.height)
        self.w, self.h = int(round(cam.width * self.scale)), int(round(cam.height * self.scale))
        S = np.diag([self.scale, self.scale, 1.0])
        self.M = (cam.R @ np.linalg.inv(S @ cam.K)).astype(np.float32)        # canvas pixel (u, v, 1) -> world ray

    def render(self, image: np.ndarray) -> np.ndarray:
        if self.scale != 1.0:
            image = cv2.resize(image, (self.w, self.h), interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR)
        if (self.h, self.w) == (self.size, self.size):
            return image
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[:self.h, :self.w] = image
        return canvas


class FootprintDetector(ImageDetector2DBase):
    """The footprint detector on whole frames of one or more cameras, one frame of one camera per call; the base
    class of every footprint detector."""

    NETWORK: Optional[str] = None        # a subclass for one image network names it: yolo, rtdetr or rfdetr

    def __init__(self, ckpt_path: Union[str, Path] = None, cameras: Dict[str, Union[dict, str, Path, ImageCamera]] = None,
                 weights_dir: Union[str, Path] = None, min_score: float = 0.35, min_valid: float = 0.5,
                 backend: str = "torch", precision: str = "auto", engine_dir: Union[str, Path] = None,
                 class_ids: Dict[str, int] = None, cuda_graph: bool = True, model_path: Union[str, Path] = None,
                 device: str = None):
        """
        :param ckpt_path: the trained detector checkpoint
        :param cameras: {sensor_name: camera description (see this module's docstring)}
        :param weights_dir: folder with the base weights named in the checkpoint (e.g. yolo26x.pt); default: the
            checkpoint's folder
        :param min_score: minimum heatmap peak probability
        :param min_valid: minimum probability of a real road user
        :param backend: "torch", or "trt" to run the image network as a TensorRT engine (built for this GPU on the
            first run and cached)
        :param precision: TensorRT precision: auto (from the GPU), fp16, bb32 or fp32
        :param engine_dir: TensorRT engine cache; default: engines/ next to the checkpoint
        :param class_ids: {family: class_id} overriding DEFAULT_CLASS_IDS
        :param cuda_graph: replay the decoder as a CUDA graph (faster; falls back by itself when memory is short)
        :param model_path: the same as ckpt_path (the name MergedDetector passes)
        :param device: accepted for MergedDetector; the detector runs on the CUDA GPU only
        """
        super().__init__()
        import torch
        from .footprint.detector import FAMILY, FootprintNet, TRTDense, to_numpy
        name = type(self).__name__
        if not torch.cuda.is_available():
            raise RuntimeError(f"{name} needs a CUDA GPU")
        if backend not in ("torch", "trt"):
            raise ValueError(f"backend must be 'torch' or 'trt', not {backend!r}")
        if precision not in ("auto", "fp16", "bb32", "fp32"):
            raise ValueError(f"precision must be auto, fp16, bb32 or fp32, not {precision!r} "
                             "(int8 needs calibration videos: build that engine with footprint.scripts.build_trt)")
        if not cameras:
            raise ValueError("no cameras given")
        ckpt_path = ckpt_path if ckpt_path is not None else model_path
        if ckpt_path is None:
            raise ValueError("ckpt_path (or model_path) is required")
        ckpt_path = Path(ckpt_path)
        weights_dir = Path(weights_dir) if weights_dir else ckpt_path.parent
        self.class_ids = {**DEFAULT_CLASS_IDS, **(class_ids or {})}
        unknown = set(self.class_ids) - set(DEFAULT_CLASS_IDS)
        if unknown:
            raise ValueError(f"unknown families in class_ids: {sorted(unknown)} (known: {sorted(DEFAULT_CLASS_IDS)})")
        self.n_views = self._load_cameras(cameras)           # images per network call
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"detector checkpoint not found: {ckpt_path}")
        self.network = network_of(torch.load(ckpt_path, map_location="cpu", weights_only=False)["args"])
        if self.NETWORK is not None and self.network != self.NETWORK:
            raise ValueError(f"{name} is for a {self.NETWORK} image network, but {ckpt_path.name} holds a "
                             f"{self.network} one")
        self.min_score, self.min_valid = min_score, min_valid
        self._family, self._to_numpy = FAMILY, to_numpy
        self._lock = threading.Lock()

        self.net = FootprintNet(str(ckpt_path), str(weights_dir), self.n_views, graph=cuda_graph)
        if backend == "trt":
            from .footprint import trt
            engine = trt.engine_for(self.net, str(ckpt_path), precision, engine_dir=engine_dir)
            self.net.dense.m.cpu()                           # the image network now runs in the engine
            torch.cuda.empty_cache()
            self.net.trt = TRTDense(engine)
        self.view_width = self.net.vw
        self._prepare()

    # ------------------------------------------------------------------------------------------------ cameras
    def _load_cameras(self, cameras) -> int:
        """Read the camera descriptions; returns how many images one network call holds."""
        self.cameras = {s: ImageCamera.from_config(c) for s, c in cameras.items()}
        fisheye = sorted(s for s, c in self.cameras.items() if c.model == "fisheye")
        if fisheye:
            raise NotImplementedError(
                f"cameras {fisheye}: model 'fisheye' (the raw fisheye frame) is not available yet: it needs the "
                "network's fisheye geometry and weights trained on raw fisheye frames. Use a ViewFootprintDetector "
                "for fisheye cameras.")
        return 1

    def _prepare(self):
        """Per-camera tables, once the network (its input size) is known."""
        self.canvases = {s: _Canvas(c, self.view_width) for s, c in self.cameras.items()}

    # ------------------------------------------------------------------------------------------------ inference
    def detect(self, image: np.ndarray, timestamp, sensor_type: str = "camera", sensor_name: str = None) -> DetectionResult2D:
        """One BGR frame of camera sensor_name -> DetectionResult2D of DetectedFootprint2D (pixels of that frame)."""
        if sensor_name not in self.canvases:
            raise KeyError(f"no camera '{sensor_name}' in this detector (cameras: {sorted(self.canvases)})")
        cv, cam = self.canvases[sensor_name], self.cameras[sensor_name]
        if image.shape[:2] != (cam.height, cam.width):
            raise ValueError(f"{sensor_name}: frame is {image.shape[1]} x {image.shape[0]}, but its camera is described "
                             f"as {cam.width} x {cam.height}")
        with self._lock:                                     # one CUDA graph: one call at a time
            c, aux, v, L, sc, fam, pad, bx = self._to_numpy(self.net([cv.render(image)], cv.M[None]))
        valid = 1 / (1 + np.exp(-v[0]))
        idx = np.flatnonzero((~pad[0]) & (valid >= self.min_valid) & (sc[0] >= self.min_score))
        lim = np.array([cam.width - 1, cam.height - 1], float)
        objects = []
        for i in idx:
            family = self._family[int(fam[0, i])]
            pts = np.concatenate([c[0, i][None], aux[0, i].reshape(-1, 2)]) / cv.scale          # frame pixels
            corners = pts[1:2] if family == "pedestrian" else pts[1:5]
            box = bx[0, i] / cv.scale
            Lc = np.tril(L[0, i])
            objects.append(DetectedFootprint2D(
                box=[round(float(v), 1) for v in np.clip(box, 0, np.r_[lim, lim])],
                class_id=self.class_ids[family],
                score=round(float(sc[0, i]), 3),
                pixel_bottom_center=np.round(pts[0], 1).tolist(),
                family=family,
                valid=round(float(valid[i]), 3),
                view=None,
                corners=np.round(corners, 1).tolist(),
                box_view=None,
                cov_g=(Lc @ Lc.T).round(6).tolist(),
            ))
        return DetectionResult2D(objects, timestamp, sensor_type)


class ViewFootprintDetector(FootprintDetector):
    """The footprint detector on upright views of fisheye frames, for one or more fisheye cameras, one frame of one
    camera per call; detections come back in raw fisheye pixels."""

    def __init__(self, ckpt_path: Union[str, Path] = None, cameras: Dict[str, Union[str, Path, FisheyeCamera]] = None,
                 weights_dir: Union[str, Path] = None, views: Dict[str, List[str]] = None, min_score: float = 0.35,
                 min_valid: float = 0.5, backend: str = "torch", precision: str = "auto",
                 engine_dir: Union[str, Path] = None, class_ids: Dict[str, int] = None,
                 merge_radius_m: Optional[Dict[str, float]] = DEFAULT_MERGE_RADIUS_M, cuda_graph: bool = True,
                 model_path: Union[str, Path] = None, device: str = None):
        """As FootprintDetector, and:
        :param cameras: {sensor_name: calibration model.json path (or a FisheyeCamera)}; the views are cut with its
            intrinsics and pose
        :param views: optional {sensor_name: [view names]} to run only some of the 7 views of a camera (az000, az060,
            az120, az180, az240, az300, nadir), e.g. to skip views that see no road
        :param merge_radius_m: {"vehicle": metres, "vru": metres}: detections of one camera closer than this on the
            ground are merged (the most probable one is kept). None or {} keeps every view's detections.
        """
        self._view_selection = views
        self.merge_radius_m = dict(merge_radius_m or {})
        super().__init__(ckpt_path=ckpt_path, cameras=cameras, weights_dir=weights_dir, min_score=min_score,
                         min_valid=min_valid, backend=backend, precision=precision, engine_dir=engine_dir,
                         class_ids=class_ids, cuda_graph=cuda_graph, model_path=model_path, device=device)

    def _load_cameras(self, cameras) -> int:
        self.cameras = {s: c if isinstance(c, FisheyeCamera) else load_model_json(c) for s, c in cameras.items()}
        names = [v.name for v in layout()]
        self._selected = {}
        for s in self.cameras:
            sel = (self._view_selection or {}).get(s)
            if sel is not None:
                bad = [v for v in sel if v not in names]
                if bad or not sel:
                    raise ValueError(f"{s}: views {sel} must be a non-empty subset of {names}")
            self._selected[s] = sel
        # the network runs a fixed number of views per call: the largest camera's; smaller ones are padded
        return max(len(sel) if sel is not None else len(names) for sel in self._selected.values())

    def _prepare(self):
        from .footprint.detector import CameraViews
        self.views = {s: CameraViews(cam, self.view_width, self._selected[s], self.min_score, self.min_valid)
                      for s, cam in self.cameras.items()}
        self._blank = np.zeros((self.view_width, self.view_width, 3), np.uint8)
        self._M = {}
        for s, cv in self.views.items():                     # a padded view repeats the camera's first geometry
            pad = self.n_views - len(cv)
            self._M[s] = np.concatenate([cv.M, np.repeat(cv.M[:1], pad, axis=0)]) if pad else cv.M

    # ------------------------------------------------------------------------------------------------ inference
    def detect_raw(self, image: np.ndarray, sensor_name: str) -> List[dict]:
        """One BGR fisheye frame -> the detector's detection dicts (family, score, valid, view, fisheye_px, corners,
        cov_g, box_view), one per view detection, nothing merged: the detector release's output format."""
        if sensor_name not in self.views:
            raise KeyError(f"no camera '{sensor_name}' in this detector (cameras: {sorted(self.views)})")
        cam, cv = self.cameras[sensor_name], self.views[sensor_name]
        if image.shape[:2] != (cam.height, cam.width):
            raise ValueError(f"{sensor_name}: frame is {image.shape[1]} x {image.shape[0]}, but its calibration is for "
                             f"{cam.width} x {cam.height}")
        imgs = cv.views(image) + [self._blank] * (self.n_views - len(cv))
        with self._lock:                                     # one CUDA graph: one call at a time
            out = self._to_numpy(self.net(imgs, self._M[sensor_name]))
        return cv.decode(out, 0)

    def detect(self, image: np.ndarray, timestamp, sensor_type: str = "fisheye", sensor_name: str = None) -> DetectionResult2D:
        """One BGR fisheye frame of camera sensor_name -> DetectionResult2D of DetectedFootprint2D."""
        dets = self.detect_raw(image, sensor_name)
        if self.merge_radius_m:
            dets = [dets[i] for i in self._merge(dets, self.cameras[sensor_name])]
        vcs = {vc.view.name: vc for vc in self.views[sensor_name].vcs}
        h, w = image.shape[:2]
        objects = [DetectedFootprint2D(
            box=self._fisheye_box(vcs[d["view"]], d["box_view"], w, h),
            class_id=self.class_ids[d["family"]],
            score=d["score"],
            pixel_bottom_center=d["fisheye_px"],
            family=d["family"],
            valid=d["valid"],
            view=d["view"],
            corners=d["corners"],
            box_view=[round(float(v), 1) for v in d["box_view"]],
            cov_g=[[round(float(v), 6) for v in row] for row in d["cov_g"]],
        ) for d in dets]
        return DetectionResult2D(objects, timestamp, sensor_type)

    # ------------------------------------------------------------------------------------------------ helpers
    @staticmethod
    def _fisheye_box(vc, box_view, width, height) -> List[float]:
        """The axis-aligned fisheye box around a view box (its outline carried over point by point, as straight
        lines of a view are curves in the fisheye), clipped to the image."""
        x1, y1, x2, y2 = box_view
        t = np.linspace(0.0, 1.0, _BOX_EDGE_SAMPLES)
        xs, ys = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        outline = np.concatenate([np.c_[xs, np.full_like(xs, y1)], np.c_[xs, np.full_like(xs, y2)],
                                  np.c_[np.full_like(ys, x1), ys], np.c_[np.full_like(ys, x2), ys]])
        px = vc.view_to_fisheye(outline)
        lo = np.clip(px.min(0), 0, [width - 1, height - 1])
        hi = np.clip(px.max(0), 0, [width - 1, height - 1])
        return [round(float(v), 1) for v in (lo[0], lo[1], hi[0], hi[1])]

    @staticmethod
    def _ground_m(cam: FisheyeCamera, px) -> np.ndarray:
        """Ground points (east, north; metres) of fisheye pixels by the calibrated camera model on a flat ground.
        Approximate (exact positions come from the locmap), but equally so for two views of one road user."""
        d = cam.pixel_to_ray_world(px)
        down = np.minimum(d[:, 2], -1e-3)                    # rays at or above the horizon: clamped far away
        return cam.position[:2] + d[:, :2] * (cam.position[2] / -down)[:, None]

    def _merge(self, dets: List[dict], cam: FisheyeCamera) -> List[int]:
        """Indices kept by the cross-view merge: of the detections of one group within its radius of each other, the
        most probable one (greedy, highest valid first), in their original order."""
        if len(dets) < 2:
            return list(range(len(dets)))
        g = self._ground_m(cam, [d["fisheye_px"] for d in dets])
        group = np.array([0 if d["family"] == "vehicle" else 1 for d in dets])
        radius = np.array([self.merge_radius_m.get("vehicle", 0.0), self.merge_radius_m.get("vru", 0.0)])
        valid = np.array([d["valid"] for d in dets])
        keep, used = [], np.zeros(len(dets), bool)
        for i in np.argsort(-valid, kind="stable"):
            if used[i]:
                continue
            keep.append(int(i))
            used |= (group == group[i]) & (np.linalg.norm(g - g[i], axis=1) < radius[group[i]])
        return sorted(keep)


# ---------------------------------------------------------------------------------------------- per image network
class YoloFootprintDetector(FootprintDetector):
    """FootprintDetector with a YOLO image network (YOLO26, YOLO11)."""
    NETWORK = "yolo"


class RTDETRFootprintDetector(FootprintDetector):
    """FootprintDetector with RT-DETR's image network."""
    NETWORK = "rtdetr"


class RFDETRFootprintDetector(FootprintDetector):
    """FootprintDetector with RF-DETR's encoder as the image network."""
    NETWORK = "rfdetr"


class YoloViewFootprintDetector(ViewFootprintDetector):
    """ViewFootprintDetector with a YOLO image network (YOLO26, YOLO11): the production detector is one."""
    NETWORK = "yolo"


class RTDETRViewFootprintDetector(ViewFootprintDetector):
    """ViewFootprintDetector with RT-DETR's image network."""
    NETWORK = "rtdetr"


class RFDETRViewFootprintDetector(ViewFootprintDetector):
    """ViewFootprintDetector with RF-DETR's encoder as the image network."""
    NETWORK = "rfdetr"


FOOTPRINT_DETECTORS = {c.__name__: c for c in (
    FootprintDetector, YoloFootprintDetector, RTDETRFootprintDetector, RFDETRFootprintDetector,
    ViewFootprintDetector, YoloViewFootprintDetector, RTDETRViewFootprintDetector, RFDETRViewFootprintDetector)}
