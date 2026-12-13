from msight_core.nodes import SinkNode
from msight_core.data import RoadUserListData, DetectionResultsData
from msight_base.visualizer import Visualizer
# from pathlib import Path
# import yaml
from msight_base import Frame
import cv2
from pathlib import Path
from ..utils.vis import draw_footprint


class _Display:
    """Shows a viewer node's images in windows and, optionally, also writes them to a folder.

    show: open a window per image stream (false on a machine without a screen).
    record_dir: also write the drawn images as <record_dir>/<window>/<count>.jpg, every record_every-th one.
    """

    def _init_display(self, show=True, record_dir=None, record_every=1):
        self.show = show
        self.record_dir = None if record_dir is None else Path(record_dir)
        self.record_every = max(1, int(record_every))
        self._windows, self._counts = set(), {}

    def _display(self, window, image):
        if self.show:
            if window not in self._windows:              # resizable: a fisheye frame is larger than most screens
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                self._windows.add(window)
            cv2.imshow(window, image)
            cv2.waitKey(1)
        if self.record_dir is not None:
            n = self._counts.get(window, 0)
            self._counts[window] = n + 1
            if n % self.record_every == 0:
                folder = self.record_dir / window.replace(" ", "_").replace(":", "-")
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{n:06d}.jpg"), image)


class RoadUserListViewerNode(_Display, SinkNode):
    def __init__(self, configs, basemap_path, with_traj=True, show_heading=False, show=True, record_dir=None,
                 record_every=1):
        super().__init__(configs)
        self._init_display(show, record_dir, record_every)
        self.basemap_path = basemap_path
        self.visualizer = Visualizer(basemap_path)
        self.with_traj = with_traj
        self.show_heading = show_heading
        self.step=0


    def on_message(self, data: RoadUserListData):
        self.logger.info(f"Received road user list data from sensor: {data.sensor_name}")
        road_user_list = data.road_user_list
        if not self.with_traj:
            # print(f"fused result: {len(fused_result)} objects")
            vis_image = self.visualizer.render_roaduser_points(road_user_list)
            self._display(self.name, vis_image)
            return
        result_frame = Frame(self.step)  
        for obj in road_user_list:
            # print(obj.traj_id)
            result_frame.add_object(obj)
        vis_img = self.visualizer.render(result_frame, with_traj=self.with_traj, show_heading=self.show_heading)
        self._display(self.name, vis_img)
        self.step += 1

class DetectionResults2DViewerNode(_Display, SinkNode):
    """Draws each detection result on its frame, one window per sensor. The detection node must attach the frame
    (det_config.include_sensor_data_in_result: true)."""

    def __init__(self, configs, show=True, record_dir=None, record_every=1):
        super().__init__(configs)
        self._init_display(show, record_dir, record_every)

    def on_message(self, data: DetectionResultsData):
        # print(data)
        self.logger.info(f"Received detection results from sensor: {data.sensor_name}")
        raw_image_data = data.raw_sensor_data
        if raw_image_data is None:
            if not getattr(self, "_warned_no_image", False):
                self._warned_no_image = True
                self.logger.warning("The detection results carry no frame: set det_config.include_sensor_data_in_result "
                                    "to true in the detection node's configuration")
            return
        decoded_image = raw_image_data.to_ndarray()
        detection_result = data.detection_result
        for obj in detection_result.object_list:
            # print(obj.box, obj.pixel_bottom_center)
            x1, y1, x2, y2 = map(int, obj.box)
            px, py = map(int, obj.pixel_bottom_center)
            cv2.circle(decoded_image, (px, py), 5, (0, 0, 255), -1)
            cv2.rectangle(decoded_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            draw_footprint(decoded_image, obj)
        self._display(f"{self.name} {data.sensor_name}", decoded_image)
