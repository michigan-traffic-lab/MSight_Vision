"""Precision-recall curves and AP from .pr.npz files (eval_common.py or eval_val.py).

The score threshold is swept: recall = matched detections above it / all labels (so a curve ends at the model's
proposal recall), precision = matched / all scored detections above it. AP = area under the precision envelope
(all-point interpolation). Panels: all classes, vehicles, VRU (eval_common: class 2 = pedestrians + two-wheelers;
eval_val: class 2 = pedestrians only, two-wheelers count in "all"). The dot marks the deployed threshold 0.5.
usage: python -m msight_vision.footprint.scripts.fig_pr --out pr.png "anchor_c=runs/eval/clips_anchor_c.pr.npz" ["<label>=<npz>" ...]
       (--no-plot: print the AP table only)
"""
import argparse

import numpy as np

FAMS = (("all classes", None), ("vehicles", 0), ("VRU", 2))
COLS = ["#2a6fdb", "#e0533d", "#2e9e5b", "#9b59b6", "#e39a1c", "#555555"]


def curve(d, fam, th=0.5):
    """-> recall, precision (sorted by descending score), the operating point at th, AP."""
    pos, neg = d["pos"], d["neg"]
    n_gt = len(d["gt_fam"])
    if fam is not None:
        pos, neg, n_gt = pos[d["fam_pos"] == fam], neg[d["fam_neg"] == fam], int((d["gt_fam"] == fam).sum())
    s = np.r_[pos, neg]
    tp = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s)
    ctp, cfp = np.cumsum(tp[o]), np.cumsum(1 - tp[o])
    rec, prec = ctp / max(n_gt, 1), ctp / np.maximum(ctp + cfp, 1)
    k = np.searchsorted(-s[o], -th, side="right") - 1
    ap = float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1]))
    return rec, prec, (rec[k], prec[k]) if k >= 0 else None, ap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="<label>=<file.pr.npz>")
    ap.add_argument("--out", default="pr.png")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    runs = [(r.split("=", 1)[0], np.load(r.split("=", 1)[1])) for r in a.runs]
    print(f"{'model':30s} " + " ".join(f"{n:>12s}" for n, _ in FAMS) + "   (AP)")
    for lab, d in runs:
        print(f"{lab:30s} " + " ".join(f"{curve(d, fam)[3]:12.3f}" for _, fam in FAMS))
    if a.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (fname, fam) in zip(axs, FAMS):
        for k, (lab, d) in enumerate(runs):
            rec, prec, op, apv = curve(d, fam)
            ax.plot(rec, prec, color=COLS[k % len(COLS)], lw=2, label=f"{lab}  (AP {apv:.3f})")
            if op:
                ax.plot(*op, "o", color=COLS[k % len(COLS)], ms=7, mec="white", mew=1.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0.0 if fam == 2 else 0.5, 1.005)
        ax.grid(alpha=0.3)
        ax.set_xlabel("recall (of all labels)")
        ax.set_ylabel("precision")
        ax.set_title(fname, fontsize=10)
        ax.legend(loc="lower left", fontsize=8.5, frameon=False)
    fig.text(0.5, 0.005, "points on the fisheye frame (vehicle footprint centre, VRU feet), matched on the ground "
             "(vehicles 2 m, VRU 1.5 m); views merged first. Score swept; dot = 0.5.", ha="center", fontsize=9, color="#444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out, dpi=130, facecolor="white")
    print(a.out)


if __name__ == "__main__":
    main()
