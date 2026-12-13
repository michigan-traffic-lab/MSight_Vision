"""Training / validation samples: upright views cut from labelled fisheye images, with the labels carried into them.

The training set on disk is the fisheye images plus index.jsonl (prep_dataset.py) and cameras.json
(fit_intrinsics.py). Views are rendered on the fly, so every epoch sees new ones:
  training     one random view per image and step: random yaw of the camera (any), a small random tilt (|N(0, 2)| deg),
               view azimuth uniform, depression N(40, 6) deg clipped to [25, 60], field of view 100 +- 10 deg; one view
               in 7 is a near-nadir view (78 - 90 deg down, 120 +- 10 deg wide) like the straight-down view; 50 %
               photometric jitter
  validation   the deployed layout (camera.layout: 6 ring views + the straight-down view), camera straight down
Labels per object, carried from the fisheye into the view along their rays (no ground model involved):
  vehicle / two-wheeler   the 3 labelled ground corners p0 p1 p2 (p1 the shared one); the 4th is completed in the view
                          as the parallelogram p3 = p0 + p2 - p1 (the labelling convention); contact point = the
                          parallelogram's centre (p0 + p2) / 2. 4-point polygons are used as drawn (centre = their mean).
  pedestrian              feet (the end of the line nearer the principal point: the head is higher, and a near-nadir
                          fisheye images higher points farther out) and head; contact point = feet.
An object is kept when its contact point is in front of the view, below the horizon, inside the view (with a margin
of MARGIN view sizes) and within MAX_GROUND of the nadir.
Ignore mask per view (no positive or negative training signal there), at 1/IGN_DS resolution: the dataset's ignore
regions, outside the fisheye's image circle, and outside the labelling ROI where the camera has one.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset

from .camera import NADIR_HFOV, RING_DEP, RING_HFOV, UprightView, ViewCamera, layout
from .geometry import ground_of_view_px, training_camera

MAX_GROUND = 5.0          # normalized ground distance from the nadir (45 m at 9 m): labels beyond are not trusted
MARGIN = 0.15             # a contact point may lie this fraction of the view size outside it
FAMILIES = {"veh": 0, "two": 1, "ped": 2}
FAMILY_NAMES = {0: "vehicle", 1: "two_wheeler", 2: "pedestrian"}
IGN_DS = 8                # ignore masks are stored at 1/8 of the view size


def load_index(data):
    return [json.loads(line) for line in open(Path(data) / "index.jsonl")]


def load_excluded(data):
    """Ids left out of training (data/exclude.txt, one "<id>  # reason" per line): frames with road users that were
    not labelled. Validation is never filtered."""
    p = Path(data) / "exclude.txt"
    lines = p.read_text().splitlines() if p.exists() else []
    return {line.split("#")[0].strip() for line in lines if line.split("#")[0].strip()}


def clip_of(r):
    """The recording an image comes from: camera + date + hour (frames of one clip are near-duplicates, so a clip is
    the unit of the train / validation split)."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})[_T](\d{2})", r["id"])
    return f"{r['camera']}|{m.group(1)}_{m.group(2)}" if m else f"{r['camera']}|{r['id']}"


def split_clips(rows, val_frac=0.05, seed=0, min_clips=3):
    """The production split: every intersection trains; a few whole clips of each intersection that has at least
    min_clips clips are held out, about val_frac of its images. Returns the validation ids. (The released
    val_ids.json was drawn with this function on an earlier version of the index; train.py uses that file when it
    exists, so the split stays fixed when images are added or removed.)"""
    rng = np.random.default_rng(seed)
    clips = {}
    for r in rows:
        clips.setdefault(r["site"], {}).setdefault(clip_of(r), []).append(r["id"])
    val = []
    for site in sorted(clips):
        c = clips[site]
        if len(c) < min_clips:
            continue
        keys = sorted(c)
        rng.shuffle(keys)
        n_site, got, take = sum(len(v) for v in c.values()), 0, []
        for k in keys:                                 # clips that do not overshoot the site's share by much
            if got >= val_frac * n_site:
                break
            if got + len(c[k]) <= 1.5 * val_frac * n_site and len(take) < len(keys) - 1:
                take.append(k)
                got += len(c[k])
        if not take:                                   # else its smallest clip, if that is a small part of the site
            k = min(keys, key=lambda k: len(c[k]))
            take = [k] if len(c[k]) <= 0.2 * n_site else []
        for k in take:
            val += c[k]
    return sorted(val)


def val_ids(data, rows):
    """The validation ids: data/val_ids.json if present, else drawn by split_clips."""
    p = Path(data) / "val_ids.json"
    return set(json.loads(p.read_text())) if p.exists() else set(split_clips(rows))


def intrinsics(cams, rec):
    return cams[f"{rec['camera']}@{rec['w']}x{rec['h']}"]


def transfer(view, rec, intr):
    """Labels of one fisheye image -> view-space targets (list of dicts)."""
    out = []
    W, H = view.view.width, view.view.height
    pp = np.array([intr["cx"], intr["cy"]])
    for oid, o in enumerate(rec["objects"]):
        p = np.asarray(o["pts"], float)
        uv, front = view.fisheye_to_view(p)
        if not front.all():
            continue
        if o["family"] == "ped":
            feet = 0 if np.linalg.norm(p[0] - pp) <= np.linalg.norm(p[1] - pp) else 1
            centre, aux = uv[feet], np.repeat(uv[1 - feet][None], 4, axis=0)    # aux: the head, padded to 4 points
            lab = np.ones(4, bool)
        else:
            lab = np.array([True, True, True, len(uv) != 3])            # the completed corner was not labelled
            if len(uv) == 3:
                uv = np.vstack([uv, uv[0] + uv[2] - uv[1]])
            centre, aux = (uv[0] + uv[2]) / 2 if len(p) == 3 else uv.mean(0), uv
        if (view.M @ np.r_[centre, 1.0])[2] >= 0:                   # at or above the horizon
            continue
        g = ground_of_view_px(view.M, centre[None])[0]
        if not np.isfinite(g).all() or np.linalg.norm(g) > MAX_GROUND:
            continue
        if not (-MARGIN * W <= centre[0] <= (1 + MARGIN) * W and -MARGIN * H <= centre[1] <= (1 + MARGIN) * H):
            continue
        out.append(dict(family=FAMILIES[o["family"]], label=o["label"], centre=centre, aux=aux, oid=oid, lab=lab))
    return out


class FootprintViews(Dataset):
    """train=True: one random view per image (len = number of images). train=False: the 7 deployed views of every
    image (len = 7 x images, item 7 i + k = view k of image i), deterministic."""

    def __init__(self, data, rows, cameras, train=True, view_w=640, seed=0):
        self.data, self.rows, self.cams, self.train, self.seed = Path(data), rows, cameras, train, seed
        self.w = view_w
        self.views = layout(view_w)
        self.items = ([(i, None) for i in range(len(rows))] if train
                      else [(i, k) for i in range(len(rows)) for k in range(len(self.views))])

    def __len__(self):
        return len(self.items)

    def make_view(self, i, k, rng):
        rec = self.rows[i]
        intr = intrinsics(self.cams, rec)
        w = self.w
        if k is None:
            cam = training_camera(intr, yaw_deg=rng.uniform(0, 360), tilt_deg=abs(rng.normal(0, 2.0)),
                                  tilt_az_deg=rng.uniform(0, 360))
            if rng.random() < 1 / 7:                              # like the straight-down view (1 of the 7)
                uv = UprightView("rand", az=rng.uniform(0, 360), dep=float(rng.uniform(78, 90)),
                                 hfov=float(rng.uniform(NADIR_HFOV - 10, NADIR_HFOV + 10)), width=w, height=w)
            else:
                hfov = float(rng.uniform(RING_HFOV - 10, RING_HFOV + 10))
                uv = UprightView("rand", az=rng.uniform(0, 360), dep=float(np.clip(rng.normal(RING_DEP, 6), 25, 60)),
                                 hfov=hfov, width=w, height=w)
        else:
            cam = training_camera(intr)
            uv = self.views[k]
        return rec, intr, ViewCamera(cam, uv)

    def __getitem__(self, idx):
        i, k = self.items[idx]
        rng = np.random.default_rng() if self.train else np.random.default_rng(self.seed + idx)
        rec, intr, view = self.make_view(i, k, rng)
        img = cv2.imread(str(self.data / rec["image"]))
        vimg = view.render(img)
        if self.train and rng.random() < 0.5:                       # photometric jitter
            a, b = rng.uniform(0.75, 1.25), rng.uniform(-20, 20)
            vimg = np.clip(vimg.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        ign = np.zeros((view.view.height // IGN_DS, view.view.width // IGN_DS), np.uint8)
        if rec["ignore"]:
            m = view.render(cv2.imread(str(self.data / "ignore" / rec["ignore"]), cv2.IMREAD_GRAYSCALE), cv2.INTER_NEAREST)
            ign = cv2.resize(m, ign.shape[::-1], interpolation=cv2.INTER_AREA) > 64
        ign |= cv2.resize(view.render(np.full(img.shape[:2], 255, np.uint8)), ign.shape[::-1]) < 128   # outside the fisheye
        if rec.get("roi"):                                          # outside the labelling ROI
            roi = view.render(cv2.imread(str(self.data / "roi" / rec["roi"]), cv2.IMREAD_GRAYSCALE), cv2.INTER_NEAREST)
            ign |= cv2.resize(roi, ign.shape[::-1], interpolation=cv2.INTER_AREA) < 128
        t = transfer(view, rec, intr)
        return dict(image=vimg, M=view.M.astype(np.float32), ignore=ign.astype(np.uint8),
                    family=np.array([o["family"] for o in t], np.int64),
                    centre=np.array([o["centre"] for o in t], np.float32).reshape(-1, 2),
                    aux=np.array([o["aux"] for o in t], np.float32).reshape(-1, 4, 2),
                    oid=np.array([o["oid"] for o in t], np.int64),
                    corner_lab=np.array([o["lab"] for o in t], bool).reshape(-1, 4),
                    meta=dict(id=rec["id"], camera=rec["camera"], site=rec["site"], view=view.view.name))


def collate(batch):
    return batch                                                     # variable-size targets; images go to YOLO as a list
