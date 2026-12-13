"""Shared fixtures. The tests need no message broker and, except those marked gpu, no GPU, weights or recordings."""
import logging
import os

os.environ.setdefault("MSIGHT_EDGE_DEVICE_NAME", "test")

import numpy as np
import pytest

LAT0, LON0 = 42.3009, -83.6986          # centre of the synthetic site
M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(LAT0))


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU and the example's weights, calibration and sample data")


def ground_to_latlon(east, north):
    return LAT0 + north / M_PER_DEG_LAT, LON0 + east / M_PER_DEG_LON


def latlon_to_ground(lat, lon):
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


RES_M = 0.25            # metres per pixel of the synthetic locmaps
SIZE = 400              # pixels per side: the map covers 100 m x 100 m around the centre


def pixel_of(east, north):
    """Pixel (x, y) of a ground point in the synthetic locmaps (x east, y south, centre at the image centre)."""
    return SIZE / 2 + east / RES_M, SIZE / 2 - north / RES_M


def make_locmap(cam_east, cam_north):
    xs, ys = np.meshgrid(np.arange(SIZE, dtype=np.float64), np.arange(SIZE, dtype=np.float64))
    east, north = (xs - SIZE / 2) * RES_M, (SIZE / 2 - ys) * RES_M
    lat, lon = ground_to_latlon(east, north)
    cam_lat, cam_lon = ground_to_latlon(cam_east, cam_north)
    return dict(x_map=lat, y_map=lon, res=np.full((SIZE, SIZE), RES_M, np.float32),
                d_cal=np.hypot(east - cam_east, north - cam_north).astype(np.float32),
                cam_height=np.float64(8.0), cam_lat=np.float64(cam_lat), cam_lon=np.float64(cam_lon))


@pytest.fixture
def locmaps(tmp_path):
    """{camera: locmap.npz path} of two cameras 20 m apart looking at the same flat ground."""
    paths = {}
    for name, (e, n) in {"cam_a": (-10.0, 0.0), "cam_b": (10.0, 0.0)}.items():
        paths[name] = tmp_path / f"{name}.npz"
        np.savez(paths[name], **make_locmap(e, n))
    return paths


@pytest.fixture
def no_broker(monkeypatch):
    """Build MSight nodes without a message broker: the base constructor only keeps the configs and a logger."""
    from msight_core.nodes import DataProcessingNode

    def init(self, configs):
        self.configs, self.logger, self.name = configs, logging.getLogger("test_node"), "test_node"

    monkeypatch.setattr(DataProcessingNode, "__init__", init)
