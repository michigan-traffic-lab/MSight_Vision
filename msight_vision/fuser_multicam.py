"""MultiCamFuser (multicam/multicam_fuser.py) behind the FuserBase interface: detection results in, road users out."""
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from msight_base import RoadUserPoint

from .base import DetectionResult2D
from .fuser import FuserBase
from .multicam.local_frame import LocalFrame
from .multicam.multicam_fuser import Measurement, MultiCamFuser

MIN_SCORE = 0.35          # detections below this are dropped before fusion


def footprint_dims(corners_latlon) -> tuple:
    """Footprint (length, width) in metres from 4 [lat, lon] corners in cyclic order, or (None, None)."""
    if not corners_latlon or len(corners_latlon) != 4:
        return None, None
    c = np.asarray(corners_latlon, np.float64)
    en = LocalFrame(c[0, 0], c[0, 1]).to_enu(c[:, 0], c[:, 1])
    s1, s2 = float(np.linalg.norm(en[1] - en[0])), float(np.linalg.norm(en[2] - en[1]))
    return max(s1, s2), min(s1, s2)


class MultiCamFootprintFuser(FuserBase):
    """Fuses the detections of all cameras of a site into one list of road users, keeping its objects between calls.

    Every upright view of every camera is a sensor of its own, "<camera>__<view>" (detections without a view, e.g.
    from another detector, are the sensor "<camera>"). So feed it every view's detections: do not merge one camera's
    views before the fuser (FootprintDetectionNode: merge_radius_m null); its birth rules do that.

    Each returned RoadUserPoint has
      x, y                    latitude, longitude of the fused position
      category, confidence    class id and score of the source detection
      speed, heading          the fuser's velocity: m/s, and degrees clockwise from north (only when moving)
      length, width           vehicle footprint (m) from the source detection's corners, when it has them
      position_cov            2x2 covariance (m^2, east / north) of the weighted mean of the sensors' positions
      lat, lon                the same position as x, y (x = latitude, y = longitude)
      conf_int_2sigma         2 sigma of the position along its worst direction (m)
      velocity                [east, north] m/s (speed and heading come from it; heading only above walking pace)
      footprint               the 4 ground corners [[lat, lon] x 4] (two-wheelers and vehicles): the source sensor's
                              footprint, moved as a whole by (fused position - that sensor's position), so that it
                              sits on x / y; the sensor's own corners stay in sensor_data
      fuser_id                the fuser's object id (stable while the fuser keeps the object)
      source_sensor           the sensor whose detection drives the object
      sensor_data             sensor -> its detection as a dict, source first. "box" is the detection's box in that
                              sensor's own image (the view box; trackers follow its motion); the fisheye box is kept
                              as "box_fisheye"
    """

    def __init__(self, locmaps: Dict[str, Union[str, Path]], min_score: float = MIN_SCORE, **fuser_params):
        """
        :param locmaps: {camera: path of its locmap.npz}: positions' weights, gates and covariances come from it, and
            the camera's own position (cam_lat / cam_lon, used by the birth rules) when the locmap has it
        :param min_score: detections with a lower score are ignored
        :param fuser_params: MultiCamFuser parameters by name (e.g. NEW_MAX_RANGE_M=35.0); the defaults are the
            production values
        """
        self.locmaps = {c: Path(p) for c, p in locmaps.items()}
        for c, p in self.locmaps.items():
            if not p.is_file():
                raise FileNotFoundError(f"locmap of {c} not found: {p}")
        self.min_score = min_score
        camera_pos = {}
        for c, p in self.locmaps.items():
            z = np.load(p)
            if "cam_lat" in z.files and "cam_lon" in z.files:
                camera_pos[c] = (float(z["cam_lat"]), float(z["cam_lon"]))
        self.fuser = MultiCamFuser(lambda sensor: self.locmaps.get(sensor.split("__")[0]), camera_pos, **fuser_params)

    def measurements(self, camera: str, result: DetectionResult2D) -> Dict[str, List[Measurement]]:
        """sensor -> [Measurement] of one camera frame."""
        out = {}
        for obj in result.object_list:
            if obj.lat is None or obj.lon is None or obj.score < self.min_score:
                continue
            view = getattr(obj, "view", None)
            sensor = f"{camera}__{view}" if view else camera
            box = getattr(obj, "box_view", None) or obj.box
            pixel = tuple(obj.pixel_bottom_center) if obj.pixel_bottom_center is not None else None
            out.setdefault(sensor, []).append(Measurement(
                sensor, int(obj.class_id), float(obj.score), float(obj.lat), float(obj.lon), pixel, box, obj))
        return out

    def fuse(self, detection_buffer: Dict[str, DetectionResult2D], now: Optional[float] = None) -> List[RoadUserPoint]:
        """
        :param detection_buffer: {camera: its latest DetectionResult2D} for the cameras taking part in this call;
            each result's timestamp is its capture time in seconds
        :param now: the call's time (default: the latest capture time in the buffer)
        """
        frames = {}
        for camera, result in detection_buffer.items():
            if result is None:
                continue
            for sensor, ms in self.measurements(camera, result).items():
                frames[sensor] = (float(result.timestamp), ms)
        times = [float(r.timestamp) for r in detection_buffer.values() if r is not None]
        if not times:
            return []
        now = max(times) if now is None else float(now)
        return [self._road_user(o, now) for o in self.fuser.fuse(frames, now)]

    def _road_user(self, o, now) -> RoadUserPoint:
        src = o.measurements[o.source].raw
        vru = o.class_id != 0
        corners = getattr(src, "corners_latlon", None)
        length, width = (None, None) if vru else footprint_dims(corners)
        footprint = None
        if corners is not None and len(corners) == 4:      # moved with its centre from the source's position to the fused one
            dlat, dlon = o.lat - o.measurements[o.source].lat, o.lon - o.measurements[o.source].lon
            footprint = [[float(lat + dlat), float(lon + dlon)] for lat, lon in corners]
        speed = float(np.hypot(*o.velocity))
        heading = float(np.degrees(np.arctan2(o.velocity[0], o.velocity[1]))) if speed > self.fuser.MOVING_MS else None
        sensor_data = {}
        for s in o.sensors:
            m = o.measurements[s]
            d = m.raw.to_dict()
            if m.box is not None and m.box is not d.get("box"):
                d["box_fisheye"], d["box"] = d.get("box"), list(m.box)
            sensor_data[s] = d
        return RoadUserPoint(
            x=float(o.lat), y=float(o.lon), lat=float(o.lat), lon=float(o.lon), speed=speed, heading=heading, length=length, width=width,
            category=o.class_id, confidence=float(o.score), timestamp=now, sensor_data=sensor_data,
            conf_int_2sigma=float(2.0 * np.sqrt(max(np.linalg.eigvalsh(o.cov).max(), 0.0))),
            position_cov=o.cov.tolist(), source_sensor=o.source, fuser_id=int(o.fuser_id),
            velocity=[float(o.velocity[0]), float(o.velocity[1])], footprint=footprint)
