from msight_core.nodes import DataProcessingNode, NodeConfig
from msight_core.data import ImageData, DetectionResultsData
import json
import time
from pathlib import Path

import yaml

from ..detector_footprint import DEFAULT_MERGE_RADIUS_M, FOOTPRINT_DETECTORS, ViewFootprintDetector
from ..detector_footprint_fisheye import FisheyeFootprintDetector
from ..localizer import LocmapLocalizer

DEFAULT_DETECTOR = "YoloViewFootprintDetector"


class FootprintDetectionNode(DataProcessingNode):
    """DataProcessingNode that runs a footprint detector and the locmap localizer on incoming ImageData frames.

    Detection and localization are one step here (one publication instead of two): every road user is published as a
    DetectedFootprint2D with its contact point, box and footprint corners in the camera's pixels, and lat / lon and
    position covariance (metres) from the camera's locmap, which the fuser and the tracker use downstream. One node
    serves every camera of the site file.

    Config YAML keys (paths are relative to the config file):
        site – site.json of the intersection: {"cameras": {"<sensor>": {"model": "<camera file>",
               "locmap": "<locmap.npz>"}}, "views": {"<sensor>": ["az000", ...]} (optional)}; its paths are
               relative to the site file. "model" is the fisheye calibration model.json for a view detector, and
               the camera description (.yaml / .json: intrinsics and orientation, see detector_footprint.py) for a
               whole-frame detector
        sensors – (optional) only these cameras of the site
        model_config:
            type – the detector class (default YoloViewFootprintDetector). View detectors, for fisheye cameras:
                   ViewFootprintDetector (any image network), YoloViewFootprintDetector,
                   RTDETRViewFootprintDetector, RFDETRViewFootprintDetector. Whole-frame detectors:
                   FootprintDetector (any), YoloFootprintDetector, RTDETRFootprintDetector, RFDETRFootprintDetector
            ckpt_path – the detector checkpoint (e.g. footprint_yolo26x_p2_anchor.pt)
            weights_dir – folder with the base weights the checkpoint names, e.g. yolo26x.pt (default: the
                          checkpoint's folder)
            min_score – minimum heatmap peak probability (default 0.35)
            min_valid – minimum probability of a real road user (default 0.5)
            backend – torch (default) or trt (TensorRT image network, engine built on the first run)
            precision – TensorRT precision: auto (default), fp16, bb32, fp32
            engine_dir – TensorRT engine cache (default: engines/ next to the checkpoint)
            cuda_graph – replay the decoder as a CUDA graph (default true: faster, but about 2 GB more GPU memory)
            class_ids – {vehicle, pedestrian, two_wheeler: class_id} (default 0, 4, 5)
            view detectors only:
            all_views – run all 7 views, ignoring the site's "views" (default false)
            merge_radius_m – {vehicle, vru: metres}: one camera's detections of the same road user in overlapping
                             views are merged within this ground distance (default 1.5 / 0.7); null keeps them all
        det_config:
            sensor_type – forwarded to DetectionResult2D (default "fisheye" for view detectors, else "camera")
            include_sensor_data_in_result – attach the raw ImageData to the output (default false)
            keep_unlocalized – keep detections whose contact point is off the locmap (default false)
            max_frame_age_s – real-time running: skip a frame that is already older than this many seconds when
                              the node gets to it (its creation time against this machine's clock; default null:
                              every frame is processed). When the detector is slower than the cameras the node then
                              keeps up with the newest frames instead of falling further and further behind
    """

    default_configs = NodeConfig(
        publish_topic_data_type=DetectionResultsData
    )
    LABEL = "Footprint detection"

    def __init__(self, configs, det_configs_path):
        super().__init__(configs)
        self.det_config_path = Path(det_configs_path).resolve()
        with open(self.det_config_path, "r") as f:
            self.det_config = yaml.safe_load(f)
        config_dir = self.det_config_path.parent

        def resolve(path, base):
            path = Path(path)
            return path if path.is_absolute() else (base / path).resolve()

        site_path = resolve(self.det_config["site"], config_dir)
        if site_path.is_dir():
            site_path = site_path / "site.json"
        site = json.loads(site_path.read_text(encoding="utf-8"))
        sensors = self.det_config.get("sensors") or list(site["cameras"])
        missing = [s for s in sensors if s not in site["cameras"]]
        if missing:
            raise ValueError(f"{site_path} has no camera {missing}")

        model_cfg = self.det_config["model_config"]
        det_cfg = self.det_config.get("det_config") or {}
        self.include_sensor_data_in_result = det_cfg.get("include_sensor_data_in_result", False)
        self.keep_unlocalized = det_cfg.get("keep_unlocalized", False)
        self.max_frame_age_s = det_cfg.get("max_frame_age_s")
        self.n_frames = self.n_skipped = 0

        cameras = {s: resolve(site["cameras"][s]["model"], site_path.parent) for s in sensors}
        self.detector, default_sensor_type = self._build_detector(model_cfg, det_cfg, site, sensors, cameras, config_dir, site_path)
        self.sensor_type = det_cfg.get("sensor_type", default_sensor_type)
        self.localizers = {s: LocmapLocalizer(resolve(site["cameras"][s]["locmap"], site_path.parent))
                           for s in sensors}
        self._unknown_sensors = set()

    def _build_detector(self, model_cfg, det_cfg, site, sensors, cameras, config_dir, site_path):
        """The detector for these cameras (sensor -> camera file) and the default sensor_type of its results."""
        def resolve(path, base):
            path = Path(path)
            return path if path.is_absolute() else (base / path).resolve()

        detector_type = model_cfg.get("type", DEFAULT_DETECTOR)
        if detector_type not in FOOTPRINT_DETECTORS:
            raise ValueError(f"model_config.type must be one of {sorted(FOOTPRINT_DETECTORS)}, not {detector_type!r}")
        detector_class = FOOTPRINT_DETECTORS[detector_type]
        with_views = issubclass(detector_class, ViewFootprintDetector)
        kwargs = dict(
            ckpt_path=resolve(model_cfg["ckpt_path"], config_dir),
            cameras=cameras,
            weights_dir=resolve(model_cfg["weights_dir"], config_dir) if model_cfg.get("weights_dir") else None,
            min_score=model_cfg.get("min_score", 0.35),
            min_valid=model_cfg.get("min_valid", 0.5),
            backend=model_cfg.get("backend", "torch"),
            precision=model_cfg.get("precision", "auto"),
            cuda_graph=model_cfg.get("cuda_graph", True),
            engine_dir=resolve(model_cfg["engine_dir"], config_dir) if model_cfg.get("engine_dir") else None,
            class_ids=model_cfg.get("class_ids"),
        )
        if issubclass(detector_class, FisheyeFootprintDetector) and "half" in model_cfg:
            kwargs["half"] = model_cfg["half"]
        if with_views:
            kwargs["views"] = None if model_cfg.get("all_views", False) else {
                s: v for s, v in (site.get("views") or {}).items() if s in sensors}
            kwargs["merge_radius_m"] = model_cfg.get("merge_radius_m", DEFAULT_MERGE_RADIUS_M)
        self.logger.info(f"Initializing FootprintDetectionNode with {detector_type} for {sensors} (site: {site_path})")
        detector = detector_class(**kwargs)
        ready = (f"{detector.n_views} views per frame, " + ", ".join(f"{s}: {len(detector.views[s])}" for s in sensors)
                 if with_views else "whole frames of " + ", ".join(sensors))
        self.logger.info(f"{detector_type} ({detector.network} image network) ready: {ready}")
        return detector, "fisheye" if with_views or isinstance(detector, FisheyeFootprintDetector) else "camera"

    def process(self, data: ImageData):
        sensor_name = data.sensor_name
        if sensor_name not in self.localizers:
            if sensor_name not in self._unknown_sensors:        # say it once, not on every frame
                self._unknown_sensors.add(sensor_name)
                self.logger.warning(f"Sensor '{sensor_name}' is not a configured camera of the site: its frames are skipped")
            return None
        start = time.time()
        self.n_frames += 1
        if self.max_frame_age_s is not None and data.creation_timestamp is not None:
            age = start - float(data.creation_timestamp)
            if age > self.max_frame_age_s:
                self.n_skipped += 1
                if self.n_skipped == 1 or self.n_skipped % 50 == 0:
                    self.logger.warning(f"Frame of {sensor_name} is {age:.2f}s old (limit {self.max_frame_age_s}s): skipped; "
                                        f"{self.n_skipped} of {self.n_frames} frames skipped so far")
                return None
        image = data.to_ndarray()
        result = self.detector.detect(image, data.capture_timestamp, self.sensor_type, sensor_name)
        n_detected = len(result.object_list)
        self.localizers[sensor_name].localize(result)
        if not self.keep_unlocalized:
            result.object_list = [obj for obj in result.object_list if obj.lat is not None and obj.lon is not None]
        self.logger.info(
            f"{self.LABEL} completed in {time.time() - start:.2f}s for sensor: {sensor_name}, "
            f"frame: {data.frame_id}, objects: {len(result.object_list)} ({n_detected} before localization)"
        )
        raw_sensor_data = data if self.include_sensor_data_in_result else None
        return DetectionResultsData(
            result,
            sensor_frame_id=data.frame_id,
            capture_timestamp=data.capture_timestamp,
            creation_timestamp=time.time(),
            sensor_name=sensor_name,
            raw_sensor_data=raw_sensor_data,
        )


