"""View-pixel <-> ground geometry, and the posed camera used for training images (which have no calibration).

Normalized ground: the camera is 1 unit above a flat ground, so ground coordinates are in units of the mounting
height (x 9 for metres at a typical 9 m pole). Losses that need road distances (the far-object weight, the
covariance NLL) and the network's covariance output live there; contact points and corners are also read in view
pixels (training loss in pixels / box size, see losses.py).

For a pixel (u, v) of an upright view the world ray is M (u, v, 1), M = R_view K^-1 (camera.ViewCamera.M), and its
ground point is ray_xy * (h / -ray_z). The same M comes from the calibrated camera at inference, so the network sees
the same geometry features in training and in the field.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .camera import FisheyeCamera

NADIR = Rotation.from_rotvec([np.pi, 0, 0])          # camera x east, y south, z down


def training_camera(intr, yaw_deg=0.0, tilt_deg=0.0, tilt_az_deg=0.0, height=1.0):
    """A dataset camera (intrinsics from cameras.json) posed for training: at the origin, `height` above the ground,
    looking straight down, turned by `yaw_deg` about the vertical and tilted by `tilt_deg` toward `tilt_az_deg`.

    Dataset images carry no pose, but roadside fisheyes hang looking almost straight down (calibrated Mcity cameras
    are tilted 1.7 - 2.3 deg), so straight down plus a small random tilt and any yaw covers the field cameras."""
    rot = (Rotation.from_euler("z", yaw_deg, degrees=True)
           * Rotation.from_rotvec(np.radians(tilt_deg) * np.array([np.cos(np.radians(tilt_az_deg)),
                                                                   np.sin(np.radians(tilt_az_deg)), 0.0]))
           * NADIR)
    return FisheyeCamera(width=int(intr["width"]), height=int(intr["height"]), f=float(intr["f"]),
                         cx=float(intr["cx"]), cy=float(intr["cy"]), rotvec=rot.as_rotvec(),
                         position=np.array([0.0, 0.0, height]))


def ground_of_view_px(M, uv, h=1.0):
    """Ground points of view pixels; numpy or torch (M (..., 3, 3), uv (..., N, 2)). Rays at or above the horizon
    are clamped (torch) so gradients stay finite."""
    if isinstance(uv, np.ndarray):
        d = np.concatenate([uv, np.ones_like(uv[..., :1])], -1) @ np.swapaxes(M, -1, -2)
        return d[..., :2] * (h / -d[..., 2:3])
    import torch
    d = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ M.transpose(-1, -2)
    return d[..., :2] * (h / (-d[..., 2:3]).clamp_min(1e-3))


def ray_of_px(M, uv):
    """Unit world rays of view pixels; numpy or torch."""
    if isinstance(uv, np.ndarray):
        d = np.concatenate([uv, np.ones_like(uv[..., :1])], -1) @ np.swapaxes(M, -1, -2)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)
    import torch
    d = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ M.transpose(-1, -2)
    return d / d.norm(dim=-1, keepdim=True)


def fisheye_ground(f, cx, cy, px):
    """Normalized ground points of raw fisheye pixels of a dataset camera (equidistant, looking straight down), used
    by the fisheye-frame evaluation (eval_common.py). Rays within 7 deg of the horizon are clamped (ground > 8 h)."""
    d = (np.asarray(px, float).reshape(-1, 2) - [cx, cy]) / f
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    return d * (np.tan(np.minimum(r, 1.45)) / r)[:, None]


def fisheye_px_of_ground(f, cx, cy, g):
    """Inverse of fisheye_ground: normalized ground points (N, 2) -> fisheye pixels (N, 2)."""
    g = np.asarray(g, float).reshape(-1, 2)
    rho = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
    th = np.arctan(rho)
    return np.c_[cx + f * th * g[:, 0] / rho, cy + f * th * g[:, 1] / rho]
