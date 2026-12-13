from msight_core.nodes import DataProcessingNode, NodeConfig
from msight_core.data import RoadUserListData, DetectionResultsData
from pathlib import Path
import yaml
import importlib.util
import sys
import copy

def load_class_from_file(file_path: str, class_path: str):
    module_name = Path(file_path).stem
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None:
        raise ImportError(f"Cannot load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    # Resolve class from class_path
    components = class_path.split(".")
    cls = module
    for comp in components[1:]:  # Skip the module name
        cls = getattr(cls, comp)
    return cls

class FuserNode(DataProcessingNode):
    default_configs = NodeConfig(
        publish_topic_data_type=RoadUserListData
    )
    def __init__(self, configs, fusion_configs_path):
        super().__init__(configs)
        self.config_file_path = Path(fusion_configs_path)
        with open(self.config_file_path, "r") as f:
            self.fusion_configs = yaml.safe_load(f)
        self.fuser_class_path = self.fusion_configs["fuser_config"]["class_path"]
        self.fuser_file_path = self.fusion_configs["fuser_config"]["file_path"]
        self.sensor_list = self.fusion_configs["fuser_config"]["sensor_list"]
        FuserClass = load_class_from_file(self.fuser_file_path, self.fuser_class_path)
        self.fuser = FuserClass()
        self.buffer = {sensor: None for sensor in self.sensor_list}
        assert configs.sensor_name is not None, "sensor_name must be provided in configs for the fusion node."
        self.sensor_name = self.configs.sensor_name

    def process(self, data: DetectionResultsData):
        self.buffer[data.sensor_name] = data.detection_result
        # print(data.detection_result)
        buffer = copy.copy(self.buffer)
        self.logger.info(f"Processing detection results from sensor: {data.sensor_name}")
        sensor_name = data.sensor_name
        if sensor_name not in self.sensor_list:
            raise ValueError(f"Sensor {sensor_name} not in configured sensor list: {self.sensor_list}")

        for _, detection_result in buffer.items():
            if detection_result is None:
                return None
        self.logger.info(f"All data received. Fusing detection results for sensor.")
        fused_result = self.fuser.fuse(buffer)
        road_user_list_data = RoadUserListData(
            road_user_list=fused_result,
            capture_timestamp=data.capture_timestamp,
            sensor_name=self.sensor_name
        )
        self.buffer = {sensor: None for sensor in self.sensor_list}  # Reset buffer after fusion
        # print(road_user_list_data)
        return road_user_list_data


class MultiCamFuserNode(DataProcessingNode):
    """DataProcessingNode that fuses the detections of all cameras of a site with MultiCamFootprintFuser.

    Subscribes to the cameras' DetectionResultsData (one topic carrying every camera of the site) and publishes a
    RoadUserListData per fuser call. Each camera keeps only its latest frame; the fuser runs once every camera that
    is present has a new frame, and a camera silent for absent_s is not waited for. sensor_name in the node configs
    names the fused output.

    Config YAML keys (paths are relative to the config file):
        site – site.json of the intersection: {"cameras": {"<sensor>": {"locmap": "<locmap.npz>"}}}; its paths are
               relative to the site file
        fuser_config:
            sensor_list – (optional) only these cameras of the site
            min_score – detections with a lower score are ignored (default 0.35)
            absent_s – a camera with no frame for this long is not waited for (default 1.1)
            params – MultiCamFuser parameters by name (e.g. NEW_MAX_RANGE_M: 35.0); the defaults are the
                     production values
    """
    default_configs = NodeConfig(
        publish_topic_data_type=RoadUserListData
    )

    def __init__(self, configs, fusion_configs_path):
        super().__init__(configs)
        import json
        from ..fuser_multicam import MIN_SCORE, MultiCamFootprintFuser
        self.config_file_path = Path(fusion_configs_path).resolve()
        with open(self.config_file_path, "r") as f:
            self.fusion_configs = yaml.safe_load(f)
        config_dir = self.config_file_path.parent
        site_path = Path(self.fusion_configs["site"])
        site_path = site_path if site_path.is_absolute() else (config_dir / site_path).resolve()
        if site_path.is_dir():
            site_path = site_path / "site.json"
        site = json.loads(site_path.read_text(encoding="utf-8"))
        fuser_cfg = self.fusion_configs.get("fuser_config") or {}
        self.sensor_list = fuser_cfg.get("sensor_list") or list(site["cameras"])
        missing = [s for s in self.sensor_list if s not in site["cameras"]]
        if missing:
            raise ValueError(f"{site_path} has no camera {missing}")
        self.absent_s = fuser_cfg.get("absent_s", 1.1)
        locmaps = {}
        for s in self.sensor_list:
            p = Path(site["cameras"][s]["locmap"])
            locmaps[s] = p if p.is_absolute() else (site_path.parent / p).resolve()
        self.fuser = MultiCamFootprintFuser(locmaps, min_score=fuser_cfg.get("min_score", MIN_SCORE),
                                            **(fuser_cfg.get("params") or {}))
        assert configs.sensor_name is not None, "sensor_name must be provided in configs for the fusion node."
        self.sensor_name = self.configs.sensor_name
        self.buffer = {}             # camera -> its latest detection result not yet fused
        self.last_seen = {}          # camera -> capture time of its latest frame
        self._unknown_sensors = set()
        self.logger.info(f"MultiCamFuserNode ready for {self.sensor_list} (site: {site_path})")

    def process(self, data: DetectionResultsData):
        sensor_name = data.sensor_name
        if sensor_name not in self.sensor_list:
            if sensor_name not in self._unknown_sensors:        # say it once, not on every frame
                self._unknown_sensors.add(sensor_name)
                self.logger.warning(f"Sensor '{sensor_name}' is not a configured camera of the site: its results are skipped")
            return None
        ts = float(data.capture_timestamp)
        self.buffer[sensor_name] = data.detection_result
        self.last_seen[sensor_name] = ts
        present = [c for c in self.last_seen if ts - self.last_seen[c] <= self.absent_s]
        if not all(self.buffer.get(c) is not None for c in present):
            return None
        call = {c: self.buffer[c] for c in present}
        now = max(float(r.timestamp) for r in call.values())
        fused_result = self.fuser.fuse(call, now)
        self.buffer = {}
        self.logger.info(f"Fused {len(present)} camera(s) at {now:.3f}: {len(fused_result)} road users")
        return RoadUserListData(
            road_user_list=fused_result,
            capture_timestamp=now,
            sensor_name=self.sensor_name
        )
