## python make_normal_cameras.py
"""Simulated normal cameras for testing the whole-frame footprint detectors without a normal-camera recording.

One upright view of each fisheye camera stands in for a normal (pinhole) camera looking that way: this writes, per
camera, its description (site_normal/<camera>.yaml: image size, K, R), its locmap (the fisheye locmap resampled to
the view's pixels) and the site file site_normal/site.json. view_camera_source.py then replays the fisheye recording
as those cameras' frames.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import yaml

from msight_vision.footprint.camera import ViewCamera, layout, load_model_json
from msight_vision.localizer import LocmapLocalizer

HERE = Path(__file__).resolve().parent
FISHEYE_SITE = HERE / "site" / "site.json"
OUT = HERE / "site_normal"
VIEWS = {"gs_mcity_1": "az180", "gs_mcity_2": "az060"}          # the view of each fisheye camera that plays a camera
EARTH_M = 111_194.9                                             # metres per degree of latitude


def view_camera(model_json, view_name):
    view = next(v for v in layout() if v.name == view_name)
    return ViewCamera(load_model_json(model_json), view)


def resample_locmap(fisheye_locmap, vc):
    """The fisheye locmap at the pixels of view vc (same keys the localizer and the fuser read)."""
    z = np.load(fisheye_locmap)
    h, w = vc.view.height, vc.view.width
    px = np.stack([vc.map_x.ravel(), vc.map_y.ravel()], axis=1)
    lat, lon, ok, u, v = LocmapLocalizer(fisheye_locmap).lookup(px)
    lat, lon = np.where(ok, lat, -np.inf).reshape(h, w), np.where(ok, lon, -np.inf).reshape(h, w)
    # metres per view pixel step, from the resampled ground positions
    with np.errstate(invalid="ignore"):
        north = np.where(np.isfinite(lat), lat, np.nan) * EARTH_M
        east = np.where(np.isfinite(lon), lon, np.nan) * EARTH_M * np.cos(np.radians(float(z["cam_lat"])))
        step = [np.hypot(np.diff(east, axis=a, append=np.nan), np.diff(north, axis=a, append=np.nan)) for a in (0, 1)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)           # pixels off the map: all NaN
            res = np.nanmean(np.stack(step), axis=0)
    d_cal = np.where(ok, z["d_cal"][v, u].astype(np.float32), np.nan).reshape(h, w)
    return dict(x_map=lat, y_map=lon, res=res.astype(np.float16), d_cal=d_cal.astype(np.float16),
                cam_lat=z["cam_lat"], cam_lon=z["cam_lon"], cam_height=z["cam_height"])


def main():
    site = json.loads(FISHEYE_SITE.read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    locmap_dir = (FISHEYE_SITE.parent / site["cameras"][next(iter(VIEWS))]["locmap"]).resolve().parent / "normal"
    locmap_dir.mkdir(exist_ok=True)
    cameras = {}
    for sensor, view_name in VIEWS.items():
        entry = site["cameras"][sensor]
        vc = view_camera(FISHEYE_SITE.parent / entry["model"], view_name)
        (OUT / f"{sensor}.yaml").write_text(
            f"# {sensor} as a normal camera: the {view_name} view of the fisheye camera (make_normal_cameras.py)\n"
            + yaml.safe_dump(dict(model="pinhole", width=vc.view.width, height=vc.view.height,
                                  K=np.round(vc.K, 6).tolist(), R=np.round(vc.view.R, 9).tolist()),
                             default_flow_style=None, sort_keys=False), encoding="utf-8")
        np.savez_compressed(locmap_dir / f"{sensor}.npz", **resample_locmap(FISHEYE_SITE.parent / entry["locmap"], vc))
        cameras[sensor] = {"model": f"{sensor}.yaml", "locmap": f"../../locmaps/normal/{sensor}.npz"}
        print(f"{sensor}: view {view_name} -> {OUT / (sensor + '.yaml')}, {locmap_dir / (sensor + '.npz')}")
    (OUT / "site.json").write_text(json.dumps({
        "name": site["name"] + " (one view of each fisheye camera as a normal camera)", "origin": site["origin"],
        "cameras": cameras, "fisheye_views": VIEWS}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
