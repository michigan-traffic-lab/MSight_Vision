"""Write the upright views the network trains / is evaluated on, with their labels drawn, for checking a dataset.

Training renders views on the fly (data.FootprintViews); this script writes the same samples to disk:
  <out>/<id>__<view>.jpg    the view with its labels: footprint (green, the completed 4th corner dashed grey), contact
                            point (red), pedestrian feet-head line (yellow); the ignore mask darkened
  <out>/labels.jsonl        one line per view: id, view, M (3x3), and per object family / centre / aux (view px)
--split val (default): the 7 deployed views of each validation image; --split train: --per-image random training
views of each training image.
usage: python -m msight_vision.footprint.scripts.export_views --data <training set> --out views_check [--split train] [--max-images 20]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from msight_vision.footprint.data import IGN_DS, FootprintViews, load_index, val_ids


def draw(s):
    im = s["image"].copy()
    ign = cv2.resize(s["ignore"], im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    im[ign] = (im[ign] * 0.4).astype(np.uint8)
    for f, c, a, lab in zip(s["family"], s["centre"], s["aux"], s["corner_lab"]):
        if f == 2:
            cv2.line(im, tuple(np.round(c).astype(int)), tuple(np.round(a[0]).astype(int)), (0, 220, 255), 2, cv2.LINE_AA)
        else:
            for k in range(4):
                p, q = tuple(np.round(a[k]).astype(int)), tuple(np.round(a[(k + 1) % 4]).astype(int))
                full = lab[k] and lab[(k + 1) % 4]
                cv2.line(im, p, q, (0, 220, 0) if full else (160, 160, 160), 2 if full else 1, cv2.LINE_AA)
        cv2.circle(im, tuple(np.round(c).astype(int)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--max-images", type=int, default=20)
    ap.add_argument("--per-image", type=int, default=3, help="--split train: random views per image")
    ap.add_argument("--view-width", type=int, default=640)
    a = ap.parse_args()
    rows = load_index(a.data)
    ids = val_ids(a.data, rows)
    rows = [r for r in rows if (r["id"] in ids) == (a.split == "val")][:a.max_images]
    cams = json.loads((Path(a.data) / "cameras.json").read_text())["cameras"]
    ds = FootprintViews(a.data, rows, cams, train=a.split == "train", view_w=a.view_width)
    idx = list(range(len(ds))) * (a.per_image if a.split == "train" else 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "labels.jsonl", "w") as f:
        for n, i in enumerate(idx):
            s = ds[i]
            m = s["meta"]
            name = f"{m['id']}__{m['view']}{n // len(ds) if a.split == 'train' else ''}"
            cv2.imwrite(str(out / f"{name}.jpg"), draw(s))
            f.write(json.dumps(dict(id=m["id"], view=m["view"], image=f"{name}.jpg", M=s["M"].tolist(),
                                    ignore_downsample=IGN_DS,
                                    objects=[dict(family=int(fm), centre=c.round(2).tolist(), aux=x.round(2).tolist(),
                                                  labelled_corners=lab.tolist())
                                             for fm, c, x, lab in zip(s["family"], s["centre"], s["aux"], s["corner_lab"])]))
                    + "\n")
    print(f"{len(idx)} views -> {out}")


if __name__ == "__main__":
    main()
