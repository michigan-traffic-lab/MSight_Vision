"""Per-view evaluation on the validation clips: detection (recall / precision at valid 0.5, valid AUC) and
localization of the matched road users (contact point, corners, covariance consistency).

Every validation image's 7 deployed views are cut from the fisheye with the camera straight down (no tilt), the
model runs on each, and its queries are matched to the view's labels as in training (targets.build_batch). A view
model counts a road user seen in two views twice (use eval_common.py for the per-frame protocol of the paper).
Ground errors are road distances for a 9 m pole (normalized ground x 9).

Output: <out>.json (summary + one row per matched query) and <out>.pr.npz: the valid probability of the matched
(pos) and of the unmatched trusted (neg) queries with their families, and the families of all labels; fig_pr.py
sweeps the threshold on it (recall = matched above it / all labels).
usage: python -m msight_vision.footprint.scripts.eval_val --ckpt models/footprint_yolo26x_p2_anchor.pt --data <training set> --out runs/eval/val
       [--max-images N]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from msight_vision.footprint.data import FootprintViews, collate, load_index, val_ids
from msight_vision.footprint.geometry import ground_of_view_px
from msight_vision.footprint.losses import ORDERS
from msight_vision.footprint.model import cyclic, load_model
from msight_vision.footprint.targets import run_views

H_CAM = 9.0


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    r = np.r_[pos, neg].argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="training set dir (index.jsonl, cameras.json, val_ids.json, ...)")
    ap.add_argument("--out", required=True, help="output prefix: <out>.json, <out>.pr.npz")
    ap.add_argument("--weights-dir", default="models", help="folder with the base yolo26x.pt")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--batch", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    rows = load_index(args.data)
    cams = json.loads((Path(args.data) / "cameras.json").read_text())["cameras"]
    ids = val_ids(args.data, rows)
    va = [r for r in rows if r["id"] in ids][:args.max_images]
    head, net, a = load_model(args.ckpt, args.weights_dir)
    ds = FootprintViews(args.data, va, cams, train=False, view_w=a["view_width"])
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate)
    recs, pos, neg, fam_pos, fam_neg, gt_fam = [], [], [], [], [], []
    for it, samples in enumerate(dl):
        batch, o = run_views(head, net, samples, a.get("peaks", 60))
        vprob = 1 / (1 + np.exp(-o["valid"].float().cpu().numpy()))
        centre, aux, L = (o[k].float().cpu().numpy() for k in ("centre", "aux", "cov_L"))
        t_idx, v_w = batch["t_idx"].numpy(), batch["v_w"].cpu().numpy()
        fam_b, pad = batch["family"].cpu().numpy(), batch["pad"].cpu().numpy()
        for b, s in enumerate(samples):
            gt_fam += [int(f) for f in s["family"]]
            M = s["M"].astype(np.float64)
            for q in np.flatnonzero(~pad[b]):
                if t_idx[b, q] >= 0:
                    pos.append(vprob[b, q]); fam_pos.append(int(fam_b[b, q]))
                elif v_w[b, q] > 0:
                    neg.append(vprob[b, q]); fam_neg.append(int(fam_b[b, q]))
            for q in np.flatnonzero(t_idx[b] >= 0):
                k, fam = t_idx[b, q], int(fam_b[b, q])
                gt = ground_of_view_px(M, s["centre"][k][None].astype(np.float64))[0] * H_CAM
                hp = ground_of_view_px(M, centre[b, q][None].astype(np.float64))[0] * H_CAM
                e_crn = float("nan")
                if fam != 2:                            # corners: the best of the 8 cyclic orders, on the ground
                    ga_p = ground_of_view_px(M, cyclic(aux[b, q]).astype(np.float64)) * H_CAM
                    ga_t = ground_of_view_px(M, s["aux"][k].astype(np.float64)) * H_CAM
                    e_crn = float(min(np.linalg.norm(ga_p[idx] - ga_t, axis=1).mean() for idx in ORDERS))
                z = np.linalg.solve(L[b, q].astype(np.float64) * H_CAM, hp - gt)
                e_px = float(np.linalg.norm(centre[b, q] - s["centre"][k]))
                a_ = s["aux"][k]
                diag = (float(np.linalg.norm(a_[0] - s["centre"][k])) if fam == 2 else
                        float(max(np.linalg.norm(a_[0] - a_[2]), np.linalg.norm(a_[1] - a_[3]))))
                recs.append(dict(id=s["meta"]["id"], view=s["meta"]["view"], label=int(k), family=fam,
                                 dist=float(np.linalg.norm(gt)), err_m=float(np.linalg.norm(hp - gt)), err_px=e_px,
                                 err_rel_diag=e_px / max(diag, 2.0), err_corner_m=e_crn, nees=float(z @ z)))
        if (it + 1) % 50 == 0:
            print(f"{(it + 1) * args.batch}/{len(ds)} views", flush=True)
    vp, vn = np.array(pos), np.array(neg)
    tp5, fp5 = int((vp >= 0.5).sum()), int((vn >= 0.5).sum())
    summary = dict(ckpt=str(args.ckpt), images=len(va), views=len(ds), labels=len(gt_fam), matched=len(recs),
                   label_recall=round(len(recs) / max(len(gt_fam), 1), 3), valid_auc=auc(vp, vn),
                   recall_valid50=round(tp5 / max(len(gt_fam), 1), 3), precision_valid50=round(tp5 / max(tp5 + fp5, 1), 3),
                   fp_per_view_valid50=round(fp5 / max(len(ds), 1), 3))
    for fam, name in ((0, "veh"), (1, "two"), (2, "ped")):
        r = [x for x in recs if x["family"] == fam]
        if not r:
            continue
        d = np.array([x["dist"] for x in r])
        per = {}
        for lo, hi in ((0, 15), (15, 30), (30, 45), (0, 45)):
            sel = (d >= lo) & (d < hi)
            if sel.sum() < 5:
                continue
            row = dict(n=int(sel.sum()))
            for key, col in (("centre_m", "err_m"), ("centre_px", "err_px"), ("rel_diag", "err_rel_diag"),
                             ("corner_m", "err_corner_m")):
                e = np.array([x[col] for x in r], float)[sel]
                e = e[np.isfinite(e)]
                if len(e):
                    row[key] = dict(median=round(float(np.median(e)), 4), p90=round(float(np.percentile(e, 90)), 4))
            ne = np.array([x["nees"] for x in r])[sel]
            row["nees_mean"], row["nees_median"] = round(float(ne.mean()), 2), round(float(np.median(ne)), 2)
            per[f"{lo}-{hi} m"] = row
        summary[name] = per
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(dict(summary=summary, rows=recs)))
    np.savez_compressed(args.out + ".pr.npz", pos=vp.astype(np.float32), neg=vn.astype(np.float32),
                        fam_pos=np.array(fam_pos, np.int8), fam_neg=np.array(fam_neg, np.int8),
                        gt_fam=np.array(gt_fam, np.int8), n_views=len(ds))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
