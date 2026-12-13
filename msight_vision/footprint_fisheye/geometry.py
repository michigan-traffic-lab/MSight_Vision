"""Pixel -> ray / ground geometry of the fisheye footprint network (the inference part of the research
code's geometry.py: fisheye_camera_research/code/footprint).  set_fisheye(True) selects the equidistant fisheye model."""
import numpy as np


def ground_of_view_px(M, uv, h=1.0):
    """Ground points of view pixels; works on numpy or torch (M (..., 3, 3), uv (..., N, 2))."""
    if isinstance(uv, np.ndarray):
        d = np.concatenate([uv, np.ones_like(uv[..., :1])], -1) @ np.swapaxes(M, -1, -2)
        return d[..., :2] * (h / -d[..., 2:3])
    import torch
    d = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ M.transpose(-1, -2)
    return d[..., :2] * (h / (-d[..., 2:3]).clamp_min(1e-3))


# ---- raw-fisheye mode ------------------------------------------------------------------------------------------------
# The fisheye experiments run the network on the raw fisheye frame. Their per-image matrix is then K = [[f, 0, cx],
# [0, f, cy], [0, 0, 1]] of an equidistant fisheye (the dataset cameras' model: r = f theta) looking straight down
# from height 1 (the training camera without tilt; the frame is rotated about (cx, cy) for yaw instead), and
# ground_of_view_px / ray_of_px dispatch on FISHEYE, so every caller (losses, geometry features, evaluation) works
# unchanged on either kind of image.
FISHEYE = False
MAX_THETA = 1.45                                      # rad: rays closer to the horizon are clamped (ground > 8 h)


def set_fisheye(on=True):
    global FISHEYE
    FISHEYE = bool(on)


def fisheye_K(f, cx, cy):
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], np.float32)


def _fisheye_dir(K, uv):
    """Unit ray (x, y in the image axes, z up) of fisheye pixels; numpy or torch."""
    if isinstance(uv, np.ndarray):
        f, cx, cy = K[..., 0, 0][..., None], K[..., 0, 2][..., None], K[..., 1, 2][..., None]
        dx, dy = (uv[..., 0] - cx) / f, (uv[..., 1] - cy) / f
        r = np.maximum(np.hypot(dx, dy), 1e-9)
        th = np.minimum(r, MAX_THETA)
        s = np.sin(th) / r
        return np.stack([dx * s, dy * s, -np.cos(th)], -1)
    import torch
    f, cx, cy = K[..., 0, 0][..., None], K[..., 0, 2][..., None], K[..., 1, 2][..., None]
    dx, dy = (uv[..., 0] - cx) / f, (uv[..., 1] - cy) / f
    r = torch.sqrt(dx * dx + dy * dy + 1e-12)
    th = r.clamp(max=MAX_THETA)
    s = torch.sin(th) / r
    return torch.stack([dx * s, dy * s, -torch.cos(th)], -1)


def ray_of_px(M, uv):
    """Unit gravity-frame rays of pixels (views: M (u, v, 1); fisheye: the equidistant model); numpy or torch."""
    if FISHEYE:
        return _fisheye_dir(M, uv)
    if isinstance(uv, np.ndarray):
        d = np.concatenate([uv, np.ones_like(uv[..., :1])], -1) @ np.swapaxes(M, -1, -2)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)
    import torch
    d = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ M.transpose(-1, -2)
    return d / d.norm(dim=-1, keepdim=True)


def fisheye_px_of_ground(K, g):
    """Inverse of the fisheye ground_of_view_px (numpy): ground (N, 2) at height 1 below the lens -> pixels (N, 2)."""
    g = np.asarray(g, float).reshape(-1, 2)
    rho = np.maximum(np.linalg.norm(g, axis=1), 1e-12)
    th = np.arctan(rho)
    return np.c_[K[0, 2] + K[0, 0] * th * g[:, 0] / rho, K[1, 2] + K[1, 1] * th * g[:, 1] / rho]


_ground_of_view_px = ground_of_view_px


def ground_of_view_px(M, uv, h=1.0):      # noqa: F811  (fisheye-aware; the view formula above otherwise)
    if not FISHEYE:
        return _ground_of_view_px(M, uv, h)
    d = _fisheye_dir(M, uv)
    if isinstance(d, np.ndarray):
        return d[..., :2] * (h / -d[..., 2:3])
    return d[..., :2] * (h / (-d[..., 2:3]).clamp_min(1e-3))
