from msight_base import DetectionResultBase, DetectedObjectBase, RoadUserPoint
import numpy as np
from typing import List, Dict

class DetectedObject2D(DetectedObjectBase):
    """Detected object for 2D images."""

    def __init__(self, box: list, class_id: int, score: float, pixel_bottom_center: List[float], obj_id: str = None, lat: float = None, lon: float = None, x: float = None, y: float = None):
        """
        Initialize the detected object.
        :param box: bounding box coordinates (x1, y1, x2, y2)
        :param class_id: class ID of the detected object
        :param score: confidence score of the detection
        :param obj_id: unique ID of the detected object (optional)
        :param lat: latitude of the detected object (optional)
        :param lon: longitude of the detected object (optional)
        :param x: x coordinate in the coordination of interest like utm of the detected object (optional)
        :param y: y coordinate in the coordination of intererst like utm of the detected object (optional)
        """
        super().__init__()
        self.box = box
        self.class_id = class_id
        self.score = score
        self.pixel_bottom_center = pixel_bottom_center
        self.obj_id = obj_id
        self.lat = lat
        self.lon = lon
        self.x = x
        self.y = y

    def to_dict(self):
        """
        Convert the detected object to a dictionary.
        :return: dictionary representation of the detected object
        """
        return {
            "box": self.box,
            "class_id": self.class_id,
            "score": self.score,
            "obj_id": self.obj_id,
            "lat": self.lat,
            "lon": self.lon,
            "x": self.x,
            "y": self.y,
            "pixel_bottom_center": self.pixel_bottom_center,
        }
    
    @staticmethod
    def from_dict(data: dict):
        """
        Create a DetectedObject2D instance from a dictionary.
        :param data: dictionary representation of the detected object
        :return: DetectedObject2D instance
        """
        return DetectedObject2D(
            box=data["box"],
            class_id=data["class_id"],
            score=data["score"],
            obj_id=data.get("obj_id"),
            lat=data.get("lat") or None,
            lon=data.get("lon") or None,
            x=data.get("x") or None,
            y=data.get("y") or None,
            pixel_bottom_center=data.get("pixel_bottom_center") or None,
        )

    def __repr__(self):
        return f"DetectedObject2D(box={self.box}, class_id={self.class_id}, score={self.score}, obj_id={self.obj_id}, lat={self.lat}, lon={self.lon}, x={self.x}, y={self.y})" 

class DetectedFootprint2D(DetectedObject2D):
    """A road user found by the fisheye view detector (YoloViewFootprintDetector).

    On top of DetectedObject2D (all pixel values are raw fisheye pixels):
      box                  axis-aligned box around the object in the fisheye image
      pixel_bottom_center  the ground contact point (vehicle: footprint centre, pedestrian: feet)
      score                heatmap peak probability (the score the fuser and the tracker work with)
    it carries what the footprint decoder predicts and where it was seen.
    """

    def __init__(self, box: list, class_id: int, score: float, pixel_bottom_center: List[float], family: str = None,
                 valid: float = None, view: str = None, corners: List[List[float]] = None,
                 box_view: List[float] = None, cov_g: List[List[float]] = None, cov: List[List[float]] = None,
                 corners_latlon: List[List[float]] = None, obj_id: str = None, lat: float = None, lon: float = None,
                 x: float = None, y: float = None):
        """
        :param family: "vehicle", "pedestrian" or "two_wheeler"
        :param valid: probability of a real road user (the network's "valid" output; detections below the
            detector's min_valid are never published)
        :param view: name of the upright view the detection came from (az000 .. az300, nadir)
        :param corners: footprint corners in fisheye pixels (vehicles / two-wheelers: 4, cyclic order with no fixed
            start; pedestrians: [head])
        :param box_view: the detection's box (x1, y1, x2, y2) in its view's pixels
        :param cov_g: 2x2 covariance of the contact point on the ground, in camera-height units squared
            (east / north axes)
        :param cov: 2x2 covariance of the ground position in m^2 (east / north axes), set by the localizer
        :param corners_latlon: [lat, lon] of each footprint corner, set by the localizer (None for pedestrians, and
            when a corner is off the map)
        """
        super().__init__(box, class_id, score, pixel_bottom_center, obj_id=obj_id, lat=lat, lon=lon, x=x, y=y)
        self.family = family
        self.valid = valid
        self.view = view
        self.corners = corners
        self.box_view = box_view
        self.cov_g = cov_g
        self.cov = cov
        self.corners_latlon = corners_latlon

    _EXTRA = ("family", "valid", "view", "corners", "box_view", "cov_g", "cov", "corners_latlon")

    def to_dict(self):
        d = super().to_dict()
        d.update({k: getattr(self, k) for k in self._EXTRA})
        return d

    @staticmethod
    def from_dict(data: dict):
        return DetectedFootprint2D(
            box=data["box"],
            class_id=data["class_id"],
            score=data["score"],
            pixel_bottom_center=data.get("pixel_bottom_center"),
            obj_id=data.get("obj_id"),
            lat=data.get("lat"),
            lon=data.get("lon"),
            x=data.get("x"),
            y=data.get("y"),
            **{k: data.get(k) for k in DetectedFootprint2D._EXTRA},
        )

    def __repr__(self):
        return (f"DetectedFootprint2D(family={self.family}, score={self.score}, valid={self.valid}, view={self.view}, "
                f"pixel_bottom_center={self.pixel_bottom_center}, lat={self.lat}, lon={self.lon})")


class DetectionResult2D(DetectionResultBase):
    """Detection result for 2D images."""

    def __init__(self, object_list: List[DetectedObject2D], timestamp: int, sensor_type: str):
        """
        Initialize the detection result.
        :param detected_objects: list of detected objects
        """
        super().__init__(object_list, timestamp, sensor_type)

class ImageDetector2DBase:
    def detect(self, image: np.ndarray) -> DetectionResult2D:
        """
        Detector base, a detector detects objects in the image.
        :param image: input image
        :return: list of detected objects
        """
        raise NotImplementedError("detect method not implemented")
    
class TrackerBase:
    def __init__(self):
        pass

    def track(self, list) ->Dict[str, RoadUserPoint]:
        """
        Track the detected objects in the image.
        :param detection_result: DetectionResult2D instance
        :return: updated DetectionResult2D instance with tracking information
        """
        raise NotImplementedError("track method not implemented")
