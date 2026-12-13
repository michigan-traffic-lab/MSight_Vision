"""Dataset step 1: the raw labelme labels -> one flat image folder + index.jsonl (+ ignore / ROI masks).

Raw labels (<raw>/<batch>/..., labelme json, one per fisheye frame; batches 2023_02, 2026_03, 2026_06, 2026_08_batch2):
  vehicles, two-wheelers  3 ground corners of the footprint p0 p1 p2 drawn as a linestrip, p1 the shared corner; the
                          4th is the parallelogram completion p3 = p0 + p2 - p1, done later (data.py in the views,
                          eval_common.py on the ground). A few are 4-point polygons, used as drawn.
                          Labels: sedan suv pickup van truck bus trailer other_vehicle -> "veh"; bicycle motorcycle -> "two"
  pedestrians             a 2-point line between feet and head ("pedestrian" -> "ped"). The order is not trusted: the
                          feet are the end nearer the principal point (the head is higher, and a near-nadir fisheye
                          images higher points farther out).
Other shapes are dropped (counted). Frames whose review state (.annot_review_state.json of the labelling tool) is not
"ok" are left out. The image is the json's embedded imageData or the .jpg beside it (or under raw_images/).

2026_03 cameras ship their labelling ROI (raw_images/<camera>/mask.npy, True = labelled): outside it real road users
are often unlabelled, so it is saved as roi/<camera>.png and only matched detections train there.
Some 2026_03 images carry a red overlay painted over regions that were not labelled; those pixels become an
ignore mask (no positive or negative training signal there).

index.jsonl, one line per image: {"id", "batch", "camera", "site", "image", "w", "h", "ignore": png|null, "roi": png|null,
"objects": [{"label", "family", "pts": [[x, y], ...]}]}   (pts in fisheye pixels, as labelled)
"site" (the intersection, camera name without its trailing number) is the unit for grouping; ids are unique (a frame
found twice is kept once).
usage: python -m msight_vision.footprint.scripts.prep_dataset <raw label folder> <out dir>
Then: python -m msight_vision.footprint.scripts.fit_intrinsics <out dir> ... (cameras.json), and add val_ids.json / exclude.txt (README).
"""
import argparse
import base64
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

VEH = {"sedan", "suv", "pickup", "van", "truck", "bus", "trailer", "other_vehicle"}
TWO = {"bicycle", "motorcycle"}
PED = {"pedestrian"}
HOLE_FRAC = 0.005    # overlay holes smaller than this fraction of the frame are filled (red cars, poles)
SOLID_RED = 60       # median redness (R - max(G, B)) of a painted overlay


def camera_of(batch, path):
    """(camera, site): camera id, and the intersection it belongs to (train/val split unit)."""
    name = path.stem
    if batch == "2026_03":
        cam = path.parent.name
    elif batch == "2023_02":
        m = re.search(r"_(gs_[A-Za-z0-9]+_[A-Za-z0-9]+)_", name)
        if m:
            cam = m.group(1)
        elif name.startswith("gridsmart_"):
            cam = "_".join(name.split("_")[:2])          # gridsmart_ne ... (2021 stage 1)
        else:
            cam = name.split("_clip")[0]                 # beal / bishop / georgetown
    else:
        cam = re.search(r"_(gs_.+?)_f\d+_s", name).group(1)
    cam = cam.lower()
    site = re.sub(r"\d+$", "", cam)
    if cam.startswith("gridsmart_"):
        site = "gridsmart_2021"
    return cam, site


def overlay_masks(out, rows):
    """Red ignore overlays, per camera: the overlay is a fixed region per camera (unlabelled area painted red), so
    a pixel belongs to it when it is red in most of the camera's images (red cars, lights, brick do not persist).
    Cameras whose consensus covers <1% of the frame have none. Applied to an image only if the image is red there."""
    by = defaultdict(list)
    for r in rows:
        by[r["camera"]].append(r)
    n_masks = 0
    for cam, rs in by.items():
        reds = []
        for r in rs[::max(1, len(rs) // 25)]:
            im = cv2.imread(str(out / r["image"])).astype(np.int16)
            reds.append(im[..., 2] - np.maximum(im[..., 0], im[..., 1]))
        if len({x.shape for x in reds}) > 1:
            continue
        med = np.median(np.stack(reds), 0)
        cons = (med > 25).astype(np.uint8)
        if cons.mean() < 0.01:
            continue
        cons = cv2.morphologyEx(cons, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        filled = cons.copy()
        ff = np.zeros((cons.shape[0] + 2, cons.shape[1] + 2), np.uint8)
        cv2.floodFill(filled, ff, (0, 0), 1)
        full = cons | (1 - filled)                                     # fill holes
        if full.mean() > 0.9:
            # the frame corner is red, so the labelled region is itself a hole: fill only small holes (red cars,
            # poles), and only for a solid paint overlay (natural reddish ground and the lens rim are fainter)
            _, lab, st, _ = cv2.connectedComponentsWithStats(1 - cons, connectivity=4)
            small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < HOLE_FRAC * cons.size)
            full = cons | np.isin(lab, small[small > 0]).astype(np.uint8)
            if np.median(med[full > 0]) < SOLID_RED:
                continue
        cons = full
        for r in rs:
            im = cv2.imread(str(out / r["image"])).astype(np.int16)
            if im.shape[:2] != cons.shape:
                continue
            if ((im[..., 2] - np.maximum(im[..., 0], im[..., 1])) > 25)[cons > 0].mean() > 0.5:
                r["ignore"] = f"{r['id']}.png"
                cv2.imwrite(str(out / "ignore" / r["ignore"]), cons * 255)
                n_masks += 1
    return n_masks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help="raw label folder (one sub-folder per labelling batch)")
    ap.add_argument("out", help="training set folder to write (images/, ignore/, roi/, index.jsonl)")
    a = ap.parse_args()
    src, out = Path(a.raw), Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "ignore").mkdir(exist_ok=True)
    flagged = set()
    for st in src.rglob(".annot_review_state.json"):
        flagged |= {k for k, v in json.loads(st.read_text(encoding="utf-8")).items() if v["status"] != "ok"}
    stats = dict(images=0, no_image=0, flagged=0, duplicates=0, objects=0, dropped_shapes=0, ignore_masks=0)
    rows, seen = [], set()
    for batch in sorted(p.name for p in src.iterdir() if p.is_dir()):
        for jp in sorted((src / batch).rglob("*.json")):
            if any(p.startswith(".") for p in jp.relative_to(src).parts):    # also .annot_backup/ (labelling tool)
                continue
            if jp.stem in flagged:
                stats["flagged"] += 1
                continue
            d = json.loads(jp.read_text(encoding="utf-8"))
            cam, site = camera_of(batch, jp)
            iid = f"{batch}__{cam}__{re.sub(r'[^A-Za-z0-9_.-]', '_', jp.stem)}"
            if iid in seen:                       # the same frame exported twice
                stats["duplicates"] += 1
                continue
            dst = out / "images" / f"{iid}.jpg"
            if d.get("imageData"):
                raw = base64.b64decode(d["imageData"])
            else:
                cands = [jp.with_suffix(".jpg"), Path(str(jp.with_suffix(".jpg")).replace("Label", "raw_images"))]
                hit = [c for c in cands if c.exists()]
                if not hit:
                    stats["no_image"] += 1
                    continue
                raw = hit[0].read_bytes()
            if not dst.exists():
                dst.write_bytes(raw)
            h, w = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape[:2]
            objs = []
            for s in d["shapes"]:
                lab, pts = s["label"], [list(map(float, p)) for p in s["points"]]
                if lab in PED and len(pts) == 2:
                    fam = "ped"
                elif (lab in VEH or lab in TWO) and len(pts) in (3, 4):
                    fam = "veh" if lab in VEH else "two"
                    pts = pts[:3] if s["shape_type"] == "linestrip" else pts
                else:
                    stats["dropped_shapes"] += 1
                    continue
                objs.append(dict(label=lab, family=fam, pts=pts))
            stats["objects"] += len(objs)
            stats["images"] += 1
            seen.add(iid)
            rows.append(dict(id=iid, batch=batch, camera=cam, site=site, image=f"images/{iid}.jpg",
                             w=w, h=h, ignore=None, roi=None, objects=objs))
    for f in (out / "ignore").glob("*.png"):
        f.unlink()
    stats["ignore_masks"] = overlay_masks(out, rows)
    (out / "roi").mkdir(exist_ok=True)
    for r in rows:
        m = src / r["batch"] / "raw_images" / r["camera"] / "mask.npy"
        if m.exists():
            roi = np.load(m)
            if roi.shape == (r["h"], r["w"]):
                cv2.imwrite(str(out / "roi" / f"{r['camera']}.png"), roi.astype(np.uint8) * 255)
                r["roi"] = f"{r['camera']}.png"
    (out / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(stats)


if __name__ == "__main__":
    main()
