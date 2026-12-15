from typing import List
from msight_base import RoadUserPoint, TrajectoryManager
from geopy.distance import geodesic
import numpy as np


class StateEstimatorBase:
    def estimate(self, road_user_point_list: List[RoadUserPoint]) -> List[RoadUserPoint]:
        """
        Estimate the state of road users based on the provided list of RoadUserPoint instances.
        :param road_user_point_list: List of RoadUserPoint instances to estimate the state from.
        :return: Estimated state of road users.
        """
        raise NotImplementedError("StateEstimatorBase is an abstract class and cannot be instantiated directly.")
    
class FiniteDifferenceStateEstimator(StateEstimatorBase):
    def __init__(self, frame_rate=5, frame_interval=1, dist_threshold=2, min_heading_speed=0.5,
                 use_footprint_heading=False, min_footprint_aspect=1.5):
        """
        Initialize the finite difference state estimator.
        :param frame_rate: Frame rate of the video stream.
        :param frame_interval: Interval the two object to calculate the difference, the two neighbor objects has interval 0.
        :param dist_threshold: Largest movement (meters) between the two points that is trusted for a new heading; a
            larger one is taken as a tracking jump, and the previous heading is kept.
        :param min_heading_speed: Smallest speed (m/s) for a new heading. Below it the movement is mostly
            localization jitter, whose direction is random, so the previous heading is kept (a stopped car keeps
            the heading it arrived with). 0 disables this check.
        :param use_footprint_heading: Take the angle of the heading from the long axis of the object's footprint
            (RoadUserPoint.footprint, 4 ground corners) when it has one. The axis alone does not say which end is
            the front: the end nearer the direction of movement is taken, or, while the movement is not trusted
            (standing, tracking jump), the end nearer the previous heading. An object that has had no heading yet
            and is not moving gets none. Only with scale "latlon"; objects without a footprint are not affected.
        :param min_footprint_aspect: Smallest length / width of a footprint whose long axis is used; a squarer
            one (far away, cut off) does not show the direction, and the heading is found as without footprints.
        """
        self.frame_rate = frame_rate
        self.frame_interval = frame_interval
        self.trajectory_manager = TrajectoryManager(max_frames=100)
        self.dist_threshold = dist_threshold
        self.min_heading_speed = min_heading_speed
        self.use_footprint_heading = use_footprint_heading
        self.min_footprint_aspect = min_footprint_aspect

    def movement_trusted(self, temporal_distance, speed=None) -> bool:
        """Whether the movement between the two points shows the direction of travel."""
        if temporal_distance > self.dist_threshold:     # implausible jump: tracking error
            return False
        if speed is not None and speed < self.min_heading_speed:     # (nearly) standing: jitter, not movement
            return False
        return True

    def footprint_axis(self, obj: RoadUserPoint):
        """Direction of the footprint's long axis, degrees clockwise from north, in [0, 180); None without a usable
        footprint (not 4 corners, or squarer than min_footprint_aspect)."""
        corners = getattr(obj, "footprint", None)
        if corners is None or len(corners) != 4:
            return None
        c = np.asarray(corners, dtype=np.float64)                    # [lat, lon] in order around the object
        if c.shape != (4, 2) or not np.all(np.isfinite(c)):
            return None
        ne = (c - c.mean(axis=0)) * [111_194.9, 111_194.9 * np.cos(np.radians(c[:, 0].mean()))]   # [north, east] m
        a = (ne[1] - ne[0] + ne[2] - ne[3]) / 2                      # the two pairs of opposite sides, averaged
        b = (ne[2] - ne[1] + ne[3] - ne[0]) / 2
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        long_side, long_len, short_len = (a, la, lb) if la >= lb else (b, lb, la)
        if short_len <= 0 or long_len / short_len < self.min_footprint_aspect:
            return None
        return float(np.degrees(np.arctan2(long_side[1], long_side[0])) % 180)

    @staticmethod
    def nearer_end(axis, reference) -> float:
        """Of the two directions along the axis (axis, axis + 180), the one nearer the reference, in (-180, 180]."""
        best = min((axis, axis + 180), key=lambda h: abs((h - reference + 180) % 360 - 180))
        return float(-((-best + 180) % 360 - 180))

    # def calc_heading(self, obj: RoadUserPoint, anchor: RoadUserPoint, scale):
        
    def get_anchor_point(self, obj):
        traj = obj.traj
        if len(traj.steps) <= 1:
            return None
        if len(traj.steps) < self.frame_interval + 2:
            anchor_index = 0
        else:
            anchor_index = len(traj.steps) - self.frame_interval - 1
        anchor_step = traj.steps[anchor_index]
        anchor = traj.step_to_object_map[anchor_step]
        return anchor
    
    def calc_xy_difference(self, obj: RoadUserPoint, anchor: RoadUserPoint, scale="latlon"):
        """
        Calculate the difference between the object and the anchor point in the specified scale, sign is persistent.
        :param
        obj: RoadUserPoint instance representing the object.
        :param anchor: RoadUserPoint instance representing the anchor point.
        :param scale: Scale of the coordinates, either "latlon", "utm" or "meters". ("meters" and "utm" are equivalent)
        :return: Difference between the object and the anchor point in meters.
        """
        if scale == "latlon":
            lat1, lon1 = obj.x, obj.y
            lat2, lon2 = anchor.x, anchor.y
            # Calculate the distance in meters using geodesic
            dx = geodesic((lat1, lon1), (lat2, lon1)).meters
            if lat1 < lat2:
                dx = -dx
            dy = geodesic((lat1, lon1), (lat1, lon2)).meters
            if lon1 < lon2:
                dy = -dy    
        elif scale in ["utm", "meters"]:
            # just take difference
            dx = obj.x - anchor.x
            dy = obj.y - anchor.y
        else:
            raise ValueError("Invalid scale. Use 'latlon', 'utm' or 'meters'.")
        return dx, dy
    
    def calc_heading(self, dx: float, dy: float, temporal_distance, fallback, speed=None) -> float:
        """
        Calculate the heading of the object based on the difference in x and y coordinates.
        :param
        dx: Difference in x coordinates.
        :param dy: Difference in y coordinates.
        :param temporal_distance: Distance (meters) between the two points.
        :param fallback: Heading returned when the movement is not trusted (the previous heading).
        :param speed: Speed (m/s) over the two points; below min_heading_speed the fallback is returned.
        :return: Heading of the object in degree.
        """
        # clock-wise, in degree
        # north: 0, east: 90, north-east: 45
        if not self.movement_trusted(temporal_distance, speed):
            return fallback
        heading = np.arctan2(dy, dx) * 180 / np.pi
        return heading
    
    def calc_speed(self, obj: RoadUserPoint, anchor: RoadUserPoint, temporal_distance) -> float:
        """
        Calculate the speed of the object based on the difference in x and y coordinates and temporal distance.
        :param
        obj: RoadUserPoint instance representing the object.
        :param anchor: RoadUserPoint instance representing the anchor point.
        :param temporal_distance: Temporal distance between the two points.
        :return: Speed of the object in meters per second.
        """
        
        step_now = obj.frame_step
        step_anchor = anchor.frame_step
        time_difference = (step_now - step_anchor) * 1 / self.frame_rate  # in seconds
        speed = (temporal_distance / time_difference) if time_difference > 0 else 0.0
        return speed



    def estimate(self, road_user_point_list: List[RoadUserPoint], scale="latlon") -> List[RoadUserPoint]:
        """
        Estimate the state of road users based on the provided list of RoadUserPoint instances.
        :param road_user_point_list: List of RoadUserPoint instances to estimate the state from.
        :param scale: Scale of the coordinates, either "latlon", "utm" or "meters". ("meters" and "utm" are equivalent)
        :return: Estimated state of road users.
        """
        self.trajectory_manager.add_list_as_new_frame(road_user_point_list)
        for obj in road_user_point_list:
            axis = self.footprint_axis(obj) if self.use_footprint_heading and scale == "latlon" else None
            anchor = self.get_anchor_point(obj)
            if anchor is None:
                if axis is not None and obj.heading is not None:     # a heading from upstream says which end
                    obj.heading = self.nearer_end(axis, obj.heading)
                continue
            dx, dy = self.calc_xy_difference(obj, anchor, scale)
            temporal_distance = (dx**2 + dy**2)**0.5
            obj.speed = self.calc_speed(obj, anchor, temporal_distance)
            # when the movement is not trusted, keep the heading of the previous frame (not of the anchor, which is
            # frame_interval frames back: that would interleave frame_interval separate heading histories)
            previous = obj.traj.step_to_object_map[obj.traj.steps[-2]]
            upstream = obj.heading
            obj.heading = self.calc_heading(dx, dy, temporal_distance, previous.heading, speed=obj.speed)
            if axis is not None:
                # the footprint gives the angle; the movement (or, without it, the previous heading, or one from
                # upstream) only says which of its two ends is the front
                reference = obj.heading if obj.heading is not None else upstream
                obj.heading = None if reference is None else self.nearer_end(axis, reference)

        return road_user_point_list
