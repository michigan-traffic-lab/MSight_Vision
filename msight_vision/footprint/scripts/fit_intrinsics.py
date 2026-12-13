"""Dataset step 2: fisheye intrinsics (f, cx, cy) of every dataset camera from its image circle -> cameras.json.

The dataset images carry no calibration. All cameras are Gridsmart fisheyes with the same lens, so the rim of the
image circle lies at the same angle theta_rim off the axis everywhere. A circle fitted to the rim gives (cx, cy, R),
and f = R / theta_rim (equidistant model, r = f theta). theta_rim comes from reference cameras that are calibrated
(the same circle fit on their frames, f from their model.json; the released set used the two Mcity cameras), which
also checks the fitted centre against the calibrated principal point. A camera whose rim cannot be fitted (e.g. hidden
by a red overlay) gets the median of the cameras with the same frame size.
Keys: "<camera>@<w>x<h>" (a camera can change resolution between recordings).

usage: python -m msight_vision.footprint.scripts.fit_intrinsics <training set dir> --ref <frames dir> <model.json> [--ref ...]
       (<frames dir>: ~30 or more .jpg frames of a calibrated camera; <model.json>: its calibration)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def fit_circle(images):
    """(cx, cy, R) of the image circle from a stack of frames of one camera."""
    g = np.mean([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in images], axis=0)
    g = cv2.GaussianBlur(g, (0, 0), 2)
    H, W = g.shape
    c0 = np.array([W / 2, H / 2])
    inner = np.median(g[int(H * 0.3):int(H * 0.7), int(W * 0.3):int(W * 0.7)])
    thr = max(0.25 * inner, 20.0)
    edge = []
    for t in np.linspace(0, 2 * np.pi, 720, endpoint=False):
        d = np.array([np.cos(t), np.sin(t)])
        r = np.arange(200, 900, 0.5)
        p = c0 + r[:, None] * d
        ok = (p[:, 0] >= 0) & (p[:, 0] <= W - 1) & (p[:, 1] >= 0) & (p[:, 1] <= H - 1)
        r, p = r[ok], p[ok]
        v = cv2.remap(g, p[:, 0:1].astype(np.float32), p[:, 1:2].astype(np.float32), cv2.INTER_LINEAR)[:, 0]
        out = np.flatnonzero(v < thr)
        if len(out) and r[out[0]] < r[-1] - 5:          # rim inside the frame along this direction
            edge.append(c0 + r[out[0]] * d)
    e = np.array(edge).reshape(-1, 2)
    if len(e) < 150:                                     # rim hidden (e.g. red overlay over the black border)
        return None
    for _ in range(3):                                   # algebraic circle fit, then drop outliers
        A = np.c_[2 * e, np.ones(len(e))]
        b = (e ** 2).sum(1)
        cx, cy, k = np.linalg.lstsq(A, b, rcond=None)[0]
        R = np.sqrt(k + cx * cx + cy * cy)
        res = np.abs(np.hypot(e[:, 0] - cx, e[:, 1] - cy) - R)
        e = e[res < max(3 * np.median(res), 2.0)]
    return float(cx), float(cy), float(R), len(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="training set folder (index.jsonl, images/); cameras.json is written there")
    ap.add_argument("--ref", nargs=2, action="append", required=True, metavar=("FRAMES_DIR", "MODEL_JSON"),
                    help="a calibrated reference camera: a folder of its frames and its model.json")
    a = ap.parse_args()
    data = Path(a.data)
    rows = [json.loads(line) for line in open(data / "index.jsonl")]
    th = []
    ref = {}
    for frames_dir, model_json in a.ref:
        cam = Path(frames_dir).name
        frames = sorted(Path(frames_dir).glob("*.jpg"))
        cx, cy, R, n = fit_circle([cv2.imread(str(f)) for f in frames[::max(1, len(frames) // 30)][:30]])
        c = json.loads(Path(model_json).read_text())["camera"]
        th.append(R / c["f"])
        ref[cam] = dict(fit=[cx, cy, R], calib=[c["cx"], c["cy"], c["f"]], theta_rim_deg=float(np.degrees(R / c["f"])))
        print(f"{cam}: circle ({cx:.1f}, {cy:.1f}) R={R:.1f} [{n} rim pts]; calibrated pp ({c['cx']:.1f}, {c['cy']:.1f}) "
              f"f={c['f']:.1f} -> theta_rim {np.degrees(R / c['f']):.2f} deg")
    theta_rim = float(np.mean(th))
    by = defaultdict(list)
    for r in rows:
        by[r["camera"]].append(r)
    cams = {}
    for cam, rs in sorted(by.items()):
        groups = defaultdict(list)
        for r in rs:
            groups[(r["w"], r["h"])].append(r)
        for (w, h), g in groups.items():
            ims = [cv2.imread(str(data / r["image"])) for r in g[::max(1, len(g) // 30)][:30]]
            fit = fit_circle(ims)
            key = f"{cam}@{w}x{h}"
            if fit is None or not 0.5 < fit[2] / h < 0.65:
                cams[key] = dict(width=w, height=h, fallback=True, n_images=len(g))
                print(f"{key:40s} n={len(g):4d} no usable rim -> median of same-size cameras")
                continue
            cx, cy, R, n = fit
            cams[key] = dict(width=w, height=h, f=R / theta_rim, cx=cx, cy=cy, rim_radius=R, rim_points=n, n_images=len(g))
            print(f"{key:40s} n={len(g):4d} circle ({cx:7.1f}, {cy:7.1f}) R={R:6.1f} f={R / theta_rim:6.1f} [{n} rim pts]")
    for key, c in cams.items():
        if c.get("fallback"):
            same = [v for v in cams.values() if not v.get("fallback") and (v["width"], v["height"]) == (c["width"], c["height"])]
            for k in ("f", "cx", "cy", "rim_radius"):
                c[k] = float(np.median([v[k] for v in same]))
    (data / "cameras.json").write_text(json.dumps(dict(theta_rim=theta_rim, reference=ref, cameras=cams), indent=1))


if __name__ == "__main__":
    main()
