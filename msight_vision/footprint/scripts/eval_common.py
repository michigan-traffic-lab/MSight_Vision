"""The paper's detection evaluation: one protocol on the raw fisheye frame, so that view models, fisheye models and the
fisheye box detectors (OBB / HBB baselines) can be compared directly. This release evaluates the view model; the
saved .pr.npz files of the baselines in the research runs use the same format and can be plotted beside it.

Per validation frame:
  detections  every view's contact points (7 deployed views, camera straight down) mapped to the fisheye, then
              merged across views (greedy, highest valid probability first: same class within MERGE_M on the ground);
              score = valid probability
  labels      on the fisheye frame: a vehicle's / two-wheeler's 3 labelled corners completed to a parallelogram ON THE
              GROUND (g3 = g0 + g2 - g1) and its centre (g0 + g2) / 2 projected back; a pedestrian's feet. Every
              label within MAX_GROUND of the nadir.
  classes     vehicles; VRU = pedestrians + two-wheelers (the baselines have one VRU class)
  matching    per class, Hungarian on the ground distance (camera height 9 m), a match within GATE_M (vehicles 2 m,
              VRU 1.5 m), preferring confident detections. An unmatched detection is a false positive only where
              labels are trusted: inside the image circle and the labelling ROI, outside ignore regions, within
              0.9 MAX_GROUND (as in training).
Output: <out>.pr.npz (pos / neg scores with families, label families: fig_pr.py), <out>.json (recall / precision /
false positives per frame at valid 0.3 and 0.5, localization error of the matches), <out>.frames.jsonl.
usage: python -m msight_vision.footprint.scripts.eval_common --ckpt models/footprint_yolo26x_p2_anchor.pt --data <training set>
       --out runs/eval/clips_anchor_c [--max-images N]
"""
import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from msight_vision.footprint.data import FAMILIES, MAX_GROUND, FootprintViews, intrinsics, load_index, val_ids
from msight_vision.footprint.geometry import fisheye_ground, fisheye_px_of_ground
from msight_vision.footprint.model import load_model
from msight_vision.footprint.targets import run_views

H_CAM = 9.0
GATE_M = {0: 2.0, 2: 1.5}        # match gate (m): vehicles 0, VRU 2
MERGE_M = {0: 1.5, 2: 0.7}       # cross-view merge radius (m)


def frame_labels(rec, intr):
    """Labels of one frame on the fisheye: (contact points px (N, 2), class (N,): 0 vehicle, 2 VRU)."""
    f, cx, cy = float(intr["f"]), float(intr["cx"]), float(intr["cy"])
    px, fam = [], []
    for o in rec["objects"]:
        p = np.asarray(o["pts"], float)
        if o["family"] == "ped":
            c = p[0] if np.linalg.norm(p[0] - [cx, cy]) <= np.linalg.norm(p[1] - [cx, cy]) else p[1]
            g = fisheye_ground(f, cx, cy, c[None])[0]
        else:
            g4 = fisheye_ground(f, cx, cy, p)
            g = (g4[0] + g4[2]) / 2 if len(p) == 3 else g4.mean(0)
            c = fisheye_px_of_ground(f, cx, cy, g[None])[0]
        if not np.isfinite(g).all() or np.linalg.norm(g) > MAX_GROUND:
            continue
        if not (0 <= c[0] < 1280 and 0 <= c[1] < 1056):          # the research protocol's fixed canvas
            continue
        px.append(c)
        fam.append(0 if FAMILIES[o["family"]] == 0 else 2)
    return np.array(px, float).reshape(-1, 2), np.array(fam, np.int8)


def trusted_region(data, rec, intr):
    """uint8 mask (frame size): 1 where an unmatched detection may count as a false positive."""
    trust = np.zeros((rec["h"], rec["w"]), np.uint8)
    cv2.circle(trust, (int(round(float(intr["cx"]))), int(round(float(intr["cy"])))),
               int(intr.get("rim_radius", min(rec["w"], rec["h"]) / 2)), 1, -1)
    if rec.get("ignore"):
        trust[cv2.imread(str(Path(data) / "ignore" / rec["ignore"]), cv2.IMREAD_GRAYSCALE) > 64] = 0
    if rec.get("roi"):
        trust[cv2.imread(str(Path(data) / "roi" / rec["roi"]), cv2.IMREAD_GRAYSCALE) < 128] = 0
    return trust


def trusted(intr, trust, px):
    px = np.asarray(px, float).reshape(-1, 2)
    ix = np.clip(np.round(px[:, 0]).astype(int), 0, trust.shape[1] - 1)
    iy = np.clip(np.round(px[:, 1]).astype(int), 0, trust.shape[0] - 1)
    g = np.linalg.norm(fisheye_ground(float(intr["f"]), float(intr["cx"]), float(intr["cy"]), px), axis=1)
    inside = (px[:, 0] >= 0) & (px[:, 0] < trust.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < trust.shape[0])
    return inside & (trust[iy, ix] > 0) & (g < 0.9 * MAX_GROUND) & np.isfinite(g)


def merge_views(g, fam, sc):
    """Indices kept by the cross-view merge: of the points within MERGE_M of each other, the best-scored one."""
    keep, used = [], np.zeros(len(sc), bool)
    for i in np.argsort(-sc):
        if used[i]:
            continue
        keep.append(i)
        used |= (fam == fam[i]) & (np.linalg.norm(g - g[i], axis=1) < MERGE_M[int(fam[i])])
    return np.array(keep, int)


class ViewModel:
    def __init__(self, ckpt, weights_dir, data, cams):
        self.head, self.net, a = load_model(ckpt, weights_dir)
        self.vw, self.peaks, self.data, self.cams = a["view_width"], a.get("peaks", 60), data, cams

    def prepare(self, rec):
        """CPU part of one frame (its views and their labels), run ahead in worker threads."""
        ds = FootprintViews(self.data, [rec], self.cams, train=False, view_w=self.vw)
        return [ds[k] for k in range(len(ds))], [ds.make_view(0, k, None)[2] for k in range(len(ds))]

    def __call__(self, rec, prepared):
        """-> merged detections on the fisheye: (px (N, 2), class (N,), score (N,))."""
        samples, views = prepared
        batch, o = run_views(self.head, self.net, samples, self.peaks)
        keep = ~batch["pad"].cpu().numpy()
        fam = batch["family"].cpu().numpy()
        c = o["centre"].float().cpu().numpy()
        v = torch.sigmoid(o["valid"].float()).cpu().numpy()
        px, fm, sc = [], [], []
        for k in range(len(samples)):
            p = views[k].view_to_fisheye(c[k][keep[k]])
            ok = np.isfinite(p).all(1)
            px.append(p[ok]); fm.append(np.where(fam[k][keep[k]] == 0, 0, 2)[ok]); sc.append(v[k][keep[k]][ok])
        px, fm, sc = np.concatenate(px), np.concatenate(fm).astype(np.int8), np.concatenate(sc)
        if not len(sc):
            return px, fm, sc
        intr = intrinsics(self.cams, rec)
        g = fisheye_ground(float(intr["f"]), float(intr["cx"]), float(intr["cy"]), px) * H_CAM
        k = merge_views(g, fm, sc)
        return px[k], fm[k], sc[k]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="training set dir (index.jsonl, cameras.json, val_ids.json, ...)")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--weights-dir", default="models")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--prep-workers", type=int, default=4, help="threads rendering views ahead of the GPU")
    args = ap.parse_args()
    rows = load_index(args.data)
    ids = val_ids(args.data, rows)
    rows = [r for r in rows if r["id"] in ids][:args.max_images]
    cams = json.loads((Path(args.data) / "cameras.json").read_text())["cameras"]
    det = ViewModel(args.ckpt, args.weights_dir, args.data, cams)

    def prepare(rec):
        intr = intrinsics(cams, rec)
        return frame_labels(rec, intr), trusted_region(args.data, rec, intr), det.prepare(rec)

    pos, neg, fam_pos, fam_neg, gt_fam, err, frames = [], [], [], [], [], [], []
    depth = 2 * args.prep_workers
    with torch.no_grad(), ThreadPoolExecutor(args.prep_workers) as pool:
        pending = deque(pool.submit(prepare, r) for r in rows[:depth])
        for n, rec in enumerate(rows):
            (px_t, f_t), trust, prep = pending.popleft().result()
            if n + depth < len(rows):
                pending.append(pool.submit(prepare, rows[n + depth]))
            intr = intrinsics(cams, rec)
            f, cx, cy = float(intr["f"]), float(intr["cx"]), float(intr["cy"])
            px, fam, sc = det(rec, prep)
            g_t = fisheye_ground(f, cx, cy, px_t) * H_CAM if len(px_t) else np.zeros((0, 2))
            g = fisheye_ground(f, cx, cy, px) * H_CAM if len(px) else np.zeros((0, 2))
            n0 = len(gt_fam)
            gt_fam += list(f_t)
            matched = np.zeros(len(sc), bool)
            for c in (0, 2):
                d, t = np.flatnonzero(fam == c), np.flatnonzero(f_t == c)
                if not len(d) or not len(t):
                    continue
                cost = np.linalg.norm(g[d][:, None] - g_t[t][None], axis=-1)
                cost = np.where(cost < GATE_M[c], cost - 10 * sc[d][:, None], 1e6)     # prefer confident ones
                r, k = linear_sum_assignment(cost)
                ok = cost[r, k] < 1e5
                matched[d[r[ok]]] = True
                dd, tt = d[r[ok]], t[k[ok]]
                err.append(np.c_[np.linalg.norm(px[dd] - px_t[tt], axis=1), np.linalg.norm(g[dd] - g_t[tt], axis=1),
                                 np.full(len(dd), c), sc[dd], np.linalg.norm(g_t[tt], axis=1), n0 + tt])
            tr = trusted(intr, trust, px) if len(px) else np.zeros(0, bool)
            pos += list(sc[matched]); fam_pos += list(fam[matched])
            neg += list(sc[~matched & tr]); fam_neg += list(fam[~matched & tr])
            fp = ~matched & tr & (sc >= 0.5)
            frames.append(dict(id=rec["id"], camera=rec["camera"], gt_veh=int((f_t == 0).sum()), gt_vru=int((f_t == 2).sum()),
                               tp_veh=int((matched & (fam == 0) & (sc >= 0.5)).sum()),
                               tp_vru=int((matched & (fam == 2) & (sc >= 0.5)).sum()),
                               fp_veh=int((fp & (fam == 0)).sum()), fp_vru=int((fp & (fam == 2)).sum())))
            if n % 50 == 0:
                print(f"{n + 1}/{len(rows)} frames", flush=True)
    vp, vn = np.array(pos), np.array(neg)
    fam_pos, fam_neg, gt_fam = np.array(fam_pos, np.int8), np.array(fam_neg, np.int8), np.array(gt_fam, np.int8)
    E = np.concatenate(err) if err else np.zeros((0, 6))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # err: matched pairs [px error, ground error m, class, score, label range m]; err_label: the label's index
    np.savez_compressed(args.out + ".pr.npz", pos=vp.astype(np.float32), neg=vn.astype(np.float32), fam_pos=fam_pos,
                        fam_neg=fam_neg, gt_fam=gt_fam, n_views=len(rows), err=E[:, :5].astype(np.float32),
                        err_label=E[:, 5].astype(np.int64))
    s = dict(ckpt=str(args.ckpt), frames=len(rows), labels=len(gt_fam))
    for c, name in ((0, "veh"), (2, "vru")):
        n = int((gt_fam == c).sum())
        p, q = vp[fam_pos == c], vn[fam_neg == c]
        for th in (0.3, 0.5):
            tp, fp = int((p >= th).sum()), int((q >= th).sum())
            s[f"{name}@{th}"] = dict(recall=round(tp / max(n, 1), 3), precision=round(tp / max(tp + fp, 1), 3),
                                     fp_per_frame=round(fp / max(len(rows), 1), 2))
        e = E[(E[:, 2] == c) & (E[:, 3] >= 0.5)]
        s[f"{name}_loc@0.5"] = dict(n=len(e), px_median=round(float(np.median(e[:, 0])), 2) if len(e) else None,
                                    m_median=round(float(np.median(e[:, 1])), 3) if len(e) else None)
    Path(args.out + ".json").write_text(json.dumps(s, indent=1))
    Path(args.out + ".frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    print(json.dumps(s))


if __name__ == "__main__":
    main()
