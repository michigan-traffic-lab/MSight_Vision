"""The footprint detector on raw fisheye frames: one network call per frame (no views), for real-time running.

The network (footprint_fisheye/, trained by the research code's train.py --fisheye) reads the whole fisheye frame,
placed top-left on a fixed 1280 x 1056 canvas, and gives per road user the ground contact point, the footprint
corners, a probability of being a real road user and a covariance, all in pixels of that frame: the same output as the
view detectors, as DetectedFootprint2D (view None). It assumes a camera looking straight down with an equidistant
lens (r = f theta); f, cx, cy come from the camera's fisheye calibration model.json and feed the head's geometry
features only (positions are localized by the locmap, as for every detector).

Classes: FisheyeFootprintDetector takes a checkpoint with any image network; RFDETRFisheyeFootprintDetector one whose
image network is RF-DETR-M's encoder.
"""
import json
import threading
from pathlib import Path
from typing import Dict, Union

import numpy as np

from .base import DetectedFootprint2D, DetectionResult2D, ImageDetector2DBase
from .detector_footprint import DEFAULT_CLASS_IDS, FOOTPRINT_DETECTORS

FAMILY = {0: "vehicle", 1: "two_wheeler", 2: "pedestrian"}
CANVAS = (1280, 1056)          # (W, H) the network was trained on; a frame sits top-left, padded right / bottom


def fisheye_intrinsics(camera: Union[dict, str, Path]):
    """(f, cx, cy) of a fisheye calibration model.json, or of a dict holding them."""
    d = camera if isinstance(camera, dict) else json.loads(Path(camera).read_text(encoding="utf-8"))
    d = d.get("camera", d)
    return float(d["f"]), float(d["cx"] if "cx" in d else d["x0"]), float(d["cy"] if "cy" in d else d["y0"])


class FisheyeFootprintDetector(ImageDetector2DBase):
    """The footprint network on raw fisheye frames, for one or more cameras, one frame of one camera per call."""
    NETWORK = None                # a subclass names the image network its checkpoints must hold

    def __init__(self, ckpt_path: Union[str, Path] = None, cameras: Dict[str, Union[dict, str, Path]] = None,
                 min_score: float = 0.35, min_valid: float = 0.5, half: bool = True, class_ids: Dict[str, int] = None,
                 backend: str = "torch", device: str = "cuda", **unused):
        """
        :param ckpt_path: checkpoint of train.py --fisheye (head, image network weights and arguments)
        :param cameras: sensor name -> its fisheye calibration model.json (f, cx, cy are read from it)
        :param min_score: heatmap peak probability below which a candidate is dropped
        :param min_valid: probability of a real road user below which a detection is dropped
        :param half: run in half precision (autocast)
        :param class_ids: {family: class_id} overriding vehicle 0, pedestrian 4, two_wheeler 5
        :param backend: only "torch" (no TensorRT build for this network yet)
        Other keyword arguments of the view detectors (weights_dir, precision, engine_dir, cuda_graph) are accepted and
        not used, so one node configuration format serves every footprint detector.
        """
        super().__init__()
        import torch
        from .footprint_fisheye import geometry
        from .footprint_fisheye.model import CandidateHead, build_head, load_backbone
        name = type(self).__name__
        if backend != "torch":
            raise ValueError(f"{name}: backend must be 'torch' (no TensorRT build for the fisheye network yet)")
        if not cameras:
            raise ValueError("no cameras given")
        if ckpt_path is None:
            raise ValueError("ckpt_path is required")
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"detector checkpoint not found: {ckpt_path}")
        self.class_ids = {**DEFAULT_CLASS_IDS, **(class_ids or {})}
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        args = ck["args"]
        if not args.get("fisheye"):
            raise ValueError(f"{ckpt_path.name} is not a raw-fisheye checkpoint (train.py --fisheye)")
        self.network = args.get("backbone") or Path(args.get("weights", "yolo")).stem
        if self.NETWORK and not str(self.network).startswith(self.NETWORK):
            raise ValueError(f"{name} is for a {self.NETWORK} image network, but {ckpt_path.name} holds a {self.network} one")
        geometry.set_fisheye(True)                    # process-wide: the head's geometry features use the fisheye model
        self._torch, self._peaks_of = torch, CandidateHead.peaks
        self.head = build_head(args).to(device).eval()
        self.head.load_state_dict({k: v.float() for k, v in ck["head"].items()})
        self.net = load_backbone(ck, device=device, imgsz=CANVAS[0])
        self.peaks = args.get("peaks", 150)
        self.epoch = ck.get("epoch")
        self.min_score, self.min_valid, self.half, self.device = min_score, min_valid, half, device
        self.K = {s: torch.tensor(geometry.fisheye_K(*fisheye_intrinsics(c)), device=device)[None] for s, c in cameras.items()}
        self.n_views = 1
        self._lock = threading.Lock()

    def detect(self, image: np.ndarray, timestamp, sensor_type: str = "fisheye", sensor_name: str = None) -> DetectionResult2D:
        """One BGR fisheye frame of camera sensor_name -> DetectionResult2D of DetectedFootprint2D (fisheye pixels)."""
        if sensor_name not in self.K:
            raise KeyError(f"no camera '{sensor_name}' in this detector (cameras: {sorted(self.K)})")
        torch, (W, H) = self._torch, CANVAS
        h, w = image.shape[:2]
        if w > W or h > H:
            raise ValueError(f"{sensor_name}: frame is {w} x {h}, larger than the network's {W} x {H} canvas")
        canvas = np.zeros((H, W, 3), np.uint8)
        canvas[:h, :w] = image
        with self._lock, torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.half):
            _, feats, pad_top, inp_hw = self.net([canvas])
            values = self.head.features(feats)
            heat, breg = self.head.cand(values[0])
            bx, fm, sc, _ = self._peaks_of(heat.float(), breg.float(), pad_top, k=self.peaks, thr=self.min_score)[0]
            if not len(bx):
                return DetectionResult2D([], timestamp, sensor_type)
            dev = self.device
            boxes = torch.from_numpy(bx)[None].to(dev)
            fam = torch.from_numpy(fm)[None].to(dev)
            score = torch.from_numpy(sc)[None].to(dev)
            pad = torch.zeros(1, len(bx), dtype=torch.bool, device=dev)
            o = self.head(feats, pad_top, inp_hw, boxes, fam, score, self.K[sensor_name], (W, H), pad, values=values)[-1]
            centre = o["centre"][0].float().cpu().numpy()
            valid = torch.sigmoid(o["valid"][0].float()).cpu().numpy()
            L = o["cov_L"][0].float().cpu().numpy()
            aux = o["aux"][0].float().cpu().numpy().reshape(len(bx), -1, 2)
        lim = np.array([w - 1, h - 1, w - 1, h - 1], float)
        objects = []
        for i in np.flatnonzero(valid >= self.min_valid):
            family = FAMILY[int(fm[i])]
            Lc = np.tril(L[i])
            objects.append(DetectedFootprint2D(
                box=[round(float(v), 1) for v in np.clip(bx[i], 0, lim)],
                class_id=self.class_ids[family],
                score=round(float(sc[i]), 3),
                pixel_bottom_center=np.round(centre[i].astype(float), 1).tolist(),
                family=family,
                valid=round(float(valid[i]), 3),
                view=None,
                corners=np.round((aux[i][:1] if family == "pedestrian" else aux[i][:4]).astype(float), 1).tolist(),
                box_view=None,
                cov_g=(Lc @ Lc.T).astype(float).round(6).tolist(),
            ))
        return DetectionResult2D(objects, timestamp, sensor_type)


class RFDETRFisheyeFootprintDetector(FisheyeFootprintDetector):
    """Raw fisheye frames, RF-DETR-M's encoder as the image network."""
    NETWORK = "rfdetr"


FISHEYE_FOOTPRINT_DETECTORS = {c.__name__: c for c in (FisheyeFootprintDetector, RFDETRFisheyeFootprintDetector)}
FOOTPRINT_DETECTORS.update(FISHEYE_FOOTPRINT_DETECTORS)          # selectable by the detection node's model_config.type
