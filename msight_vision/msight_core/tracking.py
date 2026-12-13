from msight_core.nodes import DataProcessingNode, NodeConfig
from msight_core.data import RoadUserListData
from .. import SortTracker, GeoTracker
from pathlib import Path
import yaml
import time


class SortTrackerNode(DataProcessingNode):
    default_configs = NodeConfig(
        publish_topic_data_type=RoadUserListData
    )
    def __init__(self, configs, tracking_configs_path):
        super().__init__(configs)
        self.config_file_path = Path(tracking_configs_path)
        with open(self.config_file_path, "r") as f:
            self.tracking_configs = yaml.safe_load(f)
        self.max_age = self.tracking_configs['tracker_config'].get("max_age", 3)
        self.min_hits = self.tracking_configs['tracker_config'].get("min_hits", 1)
        self.iou_threshold = self.tracking_configs['tracker_config'].get("iou_threshold", 0.01)
        # VRU-VRU matching threshold. Unset falls back to iou_threshold.
        self.vru_iou_threshold = self.tracking_configs['tracker_config'].get("vru_iou_threshold", None)
        self.use_filtered_position = self.tracking_configs['tracker_config'].get("use_filtered_position", False)
        self.output_predicted = self.tracking_configs['tracker_config'].get("output_predicted", False)
        # Category ids that belong to the VRU group. Unset means every object is
        # treated as a vehicle, which leaves association ungated by group.
        self.vru_categories = self.tracking_configs['tracker_config'].get("vru_categories", [])
        # Post-association size veto. 0 or null disables it.
        self.raw_box_shrink_ratio = self.tracking_configs['tracker_config'].get("raw_box_shrink_ratio", 1./3.)
        # tracker_config.class_name picks the tracker class; SortTracker unless set.
        self.tracker_class = {"SortTracker": SortTracker, "GeoTracker": GeoTracker}[
            self.tracking_configs['tracker_config'].get("class_name", "SortTracker")]
        self.tracker_kwargs = dict(
            max_age=self.max_age,
            min_hits=self.min_hits,
            iou_threshold=self.iou_threshold,
            vru_iou_threshold=self.vru_iou_threshold,
            use_filtered_position=self.use_filtered_position,
            output_predicted=self.output_predicted,
            vru_categories=self.vru_categories,
            raw_box_shrink_ratio=self.raw_box_shrink_ratio
        )
        # tracker_config.params: further constructor options of the tracker class (GeoTracker: max_lost_seconds,
        # confirmation_window, speeds and noises, ...).
        self.tracker_kwargs.update(self.tracking_configs['tracker_config'].get("params") or {})
        self.tracker = self.tracker_class(**self.tracker_kwargs)
        # A tracker that takes capture times (GeoTracker) gets each message's capture time, and is started anew
        # after a gap of more than restart_gap_s between two messages; track ids stay unique.
        self.use_timestamps = getattr(self.tracker_class, "uses_timestamps", False) and \
            self.tracking_configs['tracker_config'].get("use_capture_time", True)
        self.restart_gap_s = self.tracking_configs['tracker_config'].get("restart_gap_s", None)
        self.last_timestamp = None
        self.id_offset = 0
        self.max_id = 0
        

    def process(self, data: RoadUserListData) -> RoadUserListData:
        self.logger.info(f"Processing road user list data from sensor: {data.sensor_name}")
        start = time.time()
        road_user_list = data.road_user_list
        # print(road_user_list)
        if self.use_timestamps:
            timestamp = float(data.capture_timestamp)
            if self.restart_gap_s is not None and self.last_timestamp is not None and \
                    timestamp - self.last_timestamp > self.restart_gap_s:
                self.logger.info(f"No data for {timestamp - self.last_timestamp:.1f} s: tracker restarted")
                self.tracker = self.tracker_class(**self.tracker_kwargs)
                self.id_offset = self.max_id
            self.last_timestamp = timestamp
            tracking_result = self.tracker.track(road_user_list, timestamp=timestamp)
            for point in tracking_result:
                track_id = int(point.traj_id) + self.id_offset
                self.max_id = max(self.max_id, track_id)
                point.traj_id = str(track_id)
        else:
            tracking_result = self.tracker.track(road_user_list)
        data.road_user_list = tracking_result
        self.logger.info(f"Tracking completed in {time.time() - start:.2f} seconds for sensor: {data.sensor_name}")
        return data

    