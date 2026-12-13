"""The viewers draw a detection's footprint on the image the detection result carries."""
import numpy as np
from msight_core.data import DetectionResultsData, ImageData
from msight_core.nodes import NodeConfig

from msight_vision.base import DetectedFootprint2D, DetectedObject2D, DetectionResult2D
from msight_vision.utils.vis import draw_footprint, visualize_detection_result

ORANGE = (0, 200, 255)


def vehicle():
    return DetectedFootprint2D(box=[40, 40, 120, 100], class_id=0, score=0.9, pixel_bottom_center=[80, 70],
                               family="vehicle", valid=0.9, corners=[[50, 50], [110, 50], [110, 90], [50, 90]])


def pedestrian():
    return DetectedFootprint2D(box=[150, 30, 170, 90], class_id=4, score=0.8, pixel_bottom_center=[160, 88],
                               family="pedestrian", valid=0.9, corners=[[160, 34]])


def test_draw_footprint():
    img = np.zeros((120, 200, 3), np.uint8)
    draw_footprint(img, vehicle())
    assert tuple(img[50, 80]) == ORANGE and tuple(img[90, 80]) == ORANGE          # top and bottom edges
    assert img[70, 80].sum() == 0                                                  # an outline, not filled
    img = np.zeros((120, 200, 3), np.uint8)
    draw_footprint(img, pedestrian())
    assert tuple(img[60, 160]) == ORANGE                                           # the foot-to-head line
    img = np.zeros((120, 200, 3), np.uint8)
    draw_footprint(img, DetectedObject2D([40, 40, 120, 100], 0, 0.9, [80, 100]))   # no footprint: untouched
    assert img.sum() == 0


def test_visualize_detection_result_draws_boxes_and_footprints():
    img = np.zeros((120, 200, 3), np.uint8)
    visualize_detection_result(img, DetectionResult2D([vehicle(), pedestrian()], 0.0, "fisheye"))
    assert tuple(img[50, 80]) == ORANGE and tuple(img[40, 80]) == (0, 255, 0)      # footprint, and the box


def test_viewer_nodes_draw_the_footprint(no_broker, monkeypatch):
    import cv2
    from msight_vision.msight_core import DetectionResults2DViewerNode
    shown = {}
    monkeypatch.setattr(cv2, "imshow", lambda name, image: shown.update(image=image))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    frame = ImageData.from_ndarray(np.zeros((120, 200, 3), np.uint8), "cam", capture_timestamp=1.0, is_encoded=True)
    msg = DetectionResultsData(DetectionResult2D([vehicle(), pedestrian()], 1.0, "fisheye"), capture_timestamp=1.0,
                               sensor_name="cam", raw_sensor_data=frame)
    msg = DetectionResultsData.deserialize(msg.serialize())
    DetectionResults2DViewerNode(NodeConfig()).on_message(msg)
    assert tuple(shown["image"][50, 80]) == ORANGE and tuple(shown["image"][60, 160]) == ORANGE


def test_viewer_records_one_folder_per_sensor_without_a_window(no_broker, tmp_path):
    import cv2
    from msight_vision.msight_core import DetectionResults2DViewerNode
    node = DetectionResults2DViewerNode(NodeConfig(name="vis"), show=False, record_dir=tmp_path, record_every=2)
    for i in range(4):
        for cam in ("cam_a", "cam_b"):
            frame = ImageData.from_ndarray(np.zeros((120, 200, 3), np.uint8), cam, capture_timestamp=float(i), is_encoded=True)
            node.on_message(DetectionResultsData(DetectionResult2D([vehicle()], float(i), "fisheye"),
                                                 capture_timestamp=float(i), sensor_name=cam, raw_sensor_data=frame))
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{node.name}_cam_a", f"{node.name}_cam_b"]
    assert sorted(p.name for p in (tmp_path / f"{node.name}_cam_a").iterdir()) == ["000000.jpg", "000002.jpg"]
    assert cv2.imread(str(tmp_path / f"{node.name}_cam_a" / "000000.jpg")).shape == (120, 200, 3)
    # a result without its frame is skipped, not an error
    node.on_message(DetectionResultsData(DetectionResult2D([vehicle()], 9.0, "fisheye"), capture_timestamp=9.0, sensor_name="cam_a"))
