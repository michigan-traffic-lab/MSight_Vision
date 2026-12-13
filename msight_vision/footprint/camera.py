"""Fisheye camera model and the upright virtual views the detector runs on.

Fisheye model (Kannala-Brandt): r = f * theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8), theta the
angle of a ray off the optical axis, r its pixel distance from the principal point (cx, cy). With all k = 0 it is the
equidistant fisheye r = f theta, which is what the training cameras use (fit_intrinsics.py). Camera frame: x right,
y down, z along the optical axis. World frame: east / north / up; `position` is the lens centre.

Upright views: virtual pinhole cameras defined in the world, not around the fisheye axis. A view looks along compass
azimuth `az` (0 = north, 90 = east), `dep` degrees below the horizon, with no roll, so world verticals stay vertical
and a road user looks like it does in an ordinary photo. For a view pixel (u, v, 1) the world ray is M (u, v, 1) with
M = R_view K^-1; the network reads M (geometry.py) so it knows where each pixel looks.

The view layout is fixed by training: a ring of 6 views (every 60 deg of azimuth, 40 deg down, 100 deg wide) plus one
view straight down (120 deg wide), all square (640 x 640 for the production model). The ring is wide enough that every
vehicle within about 80 m lies whole in at least one view; the straight-down view holds the road users close to and
under the pole, which the ring views only see in part. (The research code also has an older "gap-free" ring,
46 deg down / 90 deg wide / no straight-down view; the production model was neither trained nor evaluated on it.)
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

RING_DEP = 40.0          # deg below the horizon of the 6 ring views
RING_HFOV = 100.0        # deg, field of view of a ring view
NADIR_HFOV = 120.0       # deg, field of view of the straight-down view
N_RING = 6


# ------------------------------------------------------------------------------------------------ fisheye camera
@dataclass
class FisheyeCamera:
    width: int
    height: int
    f: float
    cx: float
    cy: float
    k: tuple = (0.0, 0.0, 0.0, 0.0)
    rotvec: np.ndarray = field(default_factory=lambda: np.zeros(3))      # camera -> world
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))    # east, north, up (m)

    def _distort(self, theta):
        t2 = theta * theta
        k1, k2, k3, k4 = self.k
        return theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))

    def _undistort(self, theta_d):
        if not any(self.k):
            return theta_d
        k1, k2, k3, k4 = self.k
        theta = theta_d.copy()
        for _ in range(20):                                      # Newton
            t2 = theta * theta
            g = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
            dg = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
            theta = theta - g / dg
        return theta

    @property
    def R(self):
        """Rotation camera -> world."""
        return Rotation.from_rotvec(self.rotvec).as_matrix()

    def pixel_to_ray_cam(self, px):
        px = np.asarray(px, np.float64).reshape(-1, 2)
        dx, dy = px[:, 0] - self.cx, px[:, 1] - self.cy
        theta = self._undistort(np.hypot(dx, dy) / self.f)
        phi = np.arctan2(dy, dx)
        s = np.sin(theta)
        return np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(theta)], axis=-1)

    def pixel_to_ray_world(self, px):
        return self.pixel_to_ray_cam(px) @ self.R.T

    def ray_cam_to_pixel(self, d):
        d = np.asarray(d, np.float64).reshape(-1, 3)
        theta = np.arctan2(np.hypot(d[:, 0], d[:, 1]), d[:, 2])
        phi = np.arctan2(d[:, 1], d[:, 0])
        r = self.f * self._distort(theta)
        return np.stack([self.cx + r * np.cos(phi), self.cy + r * np.sin(phi)], axis=-1)

    @classmethod
    def from_dict(cls, d):
        return cls(width=int(d["width"]), height=int(d["height"]), f=float(d["f"]), cx=float(d["cx"]), cy=float(d["cy"]),
                   k=tuple(float(v) for v in d.get("k", (0, 0, 0, 0))),
                   rotvec=np.array(d.get("rotvec_cam_to_world", (0, 0, 0)), np.float64),
                   position=np.array(d.get("position_enu_m", (0, 0, 0)), np.float64))


def load_model_json(path):
    """FisheyeCamera of a calibration model.json (written by the localization folder's calibration tool). Only the
    global camera ("camera": intrinsics + pose) is used: it defines how the views are cut out of the frame. Exact
    ground positions come later from the locmap, so the views only need to be approximately upright."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return FisheyeCamera.from_dict(d["camera"])


# ------------------------------------------------------------------------------------------------ upright views
@dataclass
class UprightView:
    name: str
    az: float            # deg, compass azimuth of the view axis (0 north, 90 east)
    dep: float           # deg below the horizon
    hfov: float = RING_HFOV
    width: int = 640
    height: int = 640

    @property
    def K(self):
        f = (self.width / 2) / np.tan(np.radians(self.hfov) / 2)
        return np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1.0]])

    @property
    def R(self):
        """View frame (x right, y down, z forward) -> world east/north/up."""
        a, d = np.radians(self.az), np.radians(self.dep)
        z = np.array([np.cos(d) * np.sin(a), np.cos(d) * np.cos(a), -np.sin(d)])
        x = np.array([np.cos(a), -np.sin(a), 0.0])
        return np.stack([x, np.cross(z, x), z], axis=1)


def layout(width=640):
    """The 7 detection views of a camera, in the order the network was trained and evaluated with: the ring
    (az000 .. az300), then the straight-down view ("nadir")."""
    ring = [UprightView(f"az{int(round(360 * i / N_RING)):03d}", 360.0 * i / N_RING, RING_DEP, RING_HFOV, width, width)
            for i in range(N_RING)]
    return ring + [UprightView("nadir", 0.0, 90.0, NADIR_HFOV, width, width)]


class ViewCamera:
    """One upright view of one posed fisheye camera: remap tables (fisheye -> view) and point transfer both ways."""

    def __init__(self, cam: FisheyeCamera, view: UprightView):
        self.cam, self.view = cam, view
        self.K = view.K
        self.Kinv = np.linalg.inv(self.K)
        self.M = view.R @ self.Kinv                       # view pixel (u, v, 1) -> world ray (the network's input)
        self.R_view_to_cam = cam.R.T @ view.R
        u, v = np.meshgrid(np.arange(view.width, dtype=np.float64), np.arange(view.height, dtype=np.float64))
        src = self.view_to_fisheye(np.c_[u.ravel(), v.ravel()]).reshape(view.height, view.width, 2)
        self.map_x, self.map_y = src[..., 0].astype(np.float32), src[..., 1].astype(np.float32)

    def view_to_fisheye(self, uv):
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        d = np.c_[uv, np.ones(len(uv))] @ self.Kinv.T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.cam.ray_cam_to_pixel(d @ self.R_view_to_cam.T)

    def fisheye_to_view(self, px):
        """Fisheye pixels -> view pixels along their rays (no ground model: works for heads too), and whether each
        point lies in front of the view."""
        v = self.cam.pixel_to_ray_world(px) @ self.view.R
        ok = v[:, 2] > 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = v[:, :2] / v[:, 2:3] * self.K[0, 0] + self.K[:2, 2]
        return uv, ok

    def render(self, fisheye_img, interp=cv2.INTER_LINEAR):
        return cv2.remap(fisheye_img, self.map_x, self.map_y, interp, borderMode=cv2.BORDER_CONSTANT)
