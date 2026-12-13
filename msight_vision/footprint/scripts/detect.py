"""Fisheye video clips -> footprint detections in fisheye pixels (INTERFACES.md section 1).

Input: <name>.mp4 + <name>.json pairs (the MSight VideoData record: "sensor_name", "capture_timestamps"), any folder
layout (folders are searched recursively), and the site description site.json (INTERFACES.md section 2): per camera
its calibration model.json (the views are cut with its intrinsics and pose) and optionally which views to run.

All cameras go through the network together: each step takes the next frame of every camera and runs all their views
as one batch (e.g. 2 cameras x 7 views = 14 images), which keeps the GPU busier than one camera at a time. The batch
shape is fixed (TensorRT engine, CUDA graph): a camera whose video has ended is padded with blank views. Each camera
has its own reader thread (video decoding + cutting the views; OpenCV releases the GIL), so the CPU keeps up with the
GPU. A site can skip views that see no road (site.json "views": {"<sensor>": ["az000", ...]}); fewer views = less work.

Output: <out>/detections/<sensor>/<clip>.jsonl, one line per processed frame:
  {"ts": capture time (epoch s), "frame": index among the clip's processed frames, "dets": [detection dicts]}
plus <clip>.done when the clip is complete, so an interrupted run resumes at the clips not done.

usage: python -m msight_vision.footprint.scripts.detect --site <site.json or its folder> --input <folders / mp4 / json> --out <dir>
       [--backend torch|trt] [--precision auto|fp16|bb32|fp32|int8] [--start <epoch s or HH:MM:SS>] [--duration s]
"""
import argparse
import datetime as dt
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from msight_vision.footprint import video_io
from msight_vision.footprint.camera import load_model_json
from msight_vision.footprint.detector import CameraViews, FootprintNet, TRTDense, to_numpy

VIEW_W = 640              # view size of the production model (checked against the checkpoint below)


def reader(clips, cv, t0, t1, every, q):
    """One camera: (clip stem, frame index, ts, views) for every frame of its clips in time order, then None."""
    try:
        for sensor, mp4, js, a, b in clips:
            if (t0 is not None and b < t0) or (t1 is not None and a > t1):
                continue
            for i, (ts, img) in enumerate(video_io.frames(mp4, js, t0, t1, every)):
                q.put((mp4.stem, i, ts, cv.views(img)))
            q.put((mp4.stem, None, None, None))          # clip finished
    except BaseException as e:                          # surface decoding errors in the main thread
        q.put(e)
    finally:
        q.put(None)


def calibration_views(net, todo, cams, order, n_steps=40):
    """INT8 calibration inputs: n_steps frames spread over each camera's clips, all views, as the network sees them."""
    V = video_io
    per = {}
    for s in order:
        clips = todo[s]
        picks = np.linspace(0, len(clips) * 300 - 1, n_steps).astype(int)
        frames = []
        for k in picks:
            c = clips[min(k // 300, len(clips) - 1)]
            for i, (ts, img) in enumerate(V.frames(c[1], c[2])):
                if i == k % 300:
                    frames.append(img)
                    break
        per[s] = frames
    out = []
    for j in range(min(len(v) for v in per.values())):
        x = net.preprocess([v for s in order for v in cams[s].views(per[s][j])])
        out.append(x.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def build_net(ckpt, weights_dir, n_views, backend, precision, calib=None, tag="", engine_dir=None):
    net = FootprintNet(ckpt, weights_dir, n_views)
    if backend == "trt":
        from msight_vision.footprint import trt
        eng = trt.engine_for(net, ckpt, precision, calib=lambda: calib(net), tag=tag, engine_dir=engine_dir)
        net.dense.m.cpu()                               # the image network now runs in the engine
        torch.cuda.empty_cache()
        net.trt = TRTDense(eng)
        print(f"[detect] TensorRT engine {Path(eng).name}", flush=True)
    return net


def run(site, site_dir, clips, out, ckpt, weights_dir, backend="torch", precision="auto", t0=None, t1=None, every=1,
        min_score=0.35, min_valid=0.5, all_views=False, engine_dir=None):
    """clips: video_io.find_clips() rows. Returns the per-sensor detection folders."""
    sensors = sorted({c[0] for c in clips})
    todo = {s: [c for c in clips if c[0] == s and not (out / "detections" / s / f"{c[1].stem}.done").exists()]
            for s in sensors}
    n_todo = sum(map(len, todo.values()))
    print(f"[detect] {len(clips)} clips of {len(sensors)} camera(s), {len(clips) - n_todo} already done", flush=True)
    if not n_todo:
        return {s: out / "detections" / s for s in sensors}
    cams = {}
    for s in sensors:
        cam = load_model_json(site_dir / site["cameras"][s]["model"])
        views = None if all_views else site.get("views", {}).get(s)
        cams[s] = CameraViews(cam, VIEW_W, views, min_score, min_valid)
    order = [s for s in sensors if todo[s]]
    n_views = sum(len(cams[s]) for s in order)
    print(f"[detect] {n_views} views per step ({', '.join(f'{s}: {len(cams[s])}' for s in order)})", flush=True)
    net = build_net(ckpt, weights_dir, n_views, backend, precision, lambda n: calibration_views(n, todo, cams, order),
                    tag=site_dir.resolve().name, engine_dir=engine_dir)
    assert net.vw == VIEW_W, f"the checkpoint was trained on {net.vw} px views"
    M = np.concatenate([cams[s].M for s in order])
    blank = np.zeros((640, 640, 3), np.uint8)
    qs = {s: queue.Queue(maxsize=8) for s in order}
    for s in order:
        threading.Thread(target=reader, args=(todo[s], cams[s], t0, t1, every, qs[s]), daemon=True).start()
    live = set(order)
    files, counts = {}, {}
    n_frames, t_start, t_last = 0, time.time(), time.time()
    while live:
        step = {}
        for s in list(live):
            while True:                                 # the camera's next frame (closing finished clips on the way)
                item = qs[s].get()
                if item is None:
                    live.discard(s)
                    break
                if isinstance(item, BaseException):
                    raise RuntimeError(f"reading {s} failed") from item
                stem, i, ts, views = item
                if i is None:
                    if (s, stem) in files:
                        files.pop((s, stem)).close()
                    (out / "detections" / s).mkdir(parents=True, exist_ok=True)
                    (out / "detections" / s / f"{stem}.done").write_text(str(counts.pop((s, stem), 0)))
                    continue
                step[s] = (stem, i, ts, views)
                break
        if not step:
            break
        imgs = [v for s in order for v in (step[s][3] if s in step else [blank] * len(cams[s]))]
        res = to_numpy(net(imgs, M))
        b0 = 0
        for s in order:
            if s in step:
                stem, i, ts, _ = step[s]
                key = (s, stem)
                if key not in files:
                    (out / "detections" / s).mkdir(parents=True, exist_ok=True)
                    files[key] = open(out / "detections" / s / f"{stem}.jsonl", "w")
                files[key].write(json.dumps({"ts": ts, "frame": i, "dets": cams[s].decode(res, b0)}) + "\n")
                counts[key] = counts.get(key, 0) + 1
                n_frames += 1
            b0 += len(cams[s])
        if time.time() - t_last > 30:
            t_last = time.time()
            el = t_last - t_start
            print(f"[detect] {n_frames} camera frames, {n_frames / el:.1f} camera frames/s", flush=True)
    for f in files.values():
        f.close()
    el = time.time() - t_start
    print(f"[detect] done: {n_frames} camera frames in {el:.0f} s ({n_frames / max(el, 1e-6):.1f} camera frames/s)", flush=True)
    del net
    torch.cuda.empty_cache()
    return {s: out / "detections" / s for s in sensors}


def parse_time(s, day_ref):
    """Epoch seconds, or local HH:MM[:SS] (America/Detroit) on the day of the first clip."""
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        d = dt.datetime.fromtimestamp(day_ref, video_io.TZ).date()
        return dt.datetime.combine(d, dt.time.fromisoformat(s), video_io.TZ).timestamp()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, help="site.json (or the folder holding it): cameras' model.json, views")
    ap.add_argument("--input", required=True, nargs="+", help="folders (searched recursively) or mp4 / json files")
    ap.add_argument("--out", required=True, help="output folder (detections/<sensor>/<clip>.jsonl are written in it)")
    ap.add_argument("--ckpt", default="models/footprint_yolo26x_p2_anchor.pt")
    ap.add_argument("--weights-dir", default="models", help="folder with the base yolo26x.pt")
    ap.add_argument("--backend", default="torch", choices=["torch", "trt"], help="image network in PyTorch or TensorRT")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp16", "bb32", "fp32", "int8"],
                    help="TensorRT precision (auto: from the GPU; int8: calibrated on this run's videos)")
    ap.add_argument("--engine-dir", help="TensorRT engine cache (default: engines/ next to the checkpoint)")
    ap.add_argument("--start", help="first time to process (epoch s or local HH:MM:SS); default: everything")
    ap.add_argument("--duration", type=float, help="seconds to process from --start (or from the first clip)")
    ap.add_argument("--end", help="last time to process (epoch s or local HH:MM:SS); overrides --duration")
    ap.add_argument("--every", type=int, default=1, help="use every n-th video frame")
    ap.add_argument("--min-score", type=float, default=0.35, help="minimum heat-peak score")
    ap.add_argument("--min-valid", type=float, default=0.5, help="minimum valid probability (the deployed threshold)")
    ap.add_argument("--all-views", action="store_true", help="run all 7 views, ignoring site.json 'views'")
    a = ap.parse_args()
    site_path = Path(a.site)
    site_path = site_path / "site.json" if site_path.is_dir() else site_path
    site_dir = site_path.parent
    site = json.loads(site_path.read_text())
    found = video_io.find_clips(a.input)
    clips = [c for c in found if c[0] in site["cameras"]]
    unknown = sorted({c[0] for c in found} - set(site["cameras"]))
    if unknown:
        print(f"[warn] {site_path} has no camera {unknown}: their clips are skipped")
    if not clips:
        raise SystemExit("no clips found (needs <name>.mp4 + <name>.json pairs of the site's cameras)")
    t0 = parse_time(a.start, clips[0][3])
    t1 = parse_time(a.end, clips[0][3])
    if a.duration and t1 is None:
        t1 = (t0 if t0 is not None else min(c[3] for c in clips)) + a.duration
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = time.time()
    run(site, site_dir, clips, out, a.ckpt, a.weights_dir, a.backend, a.precision, t0, t1, a.every,
        a.min_score, a.min_valid, a.all_views, a.engine_dir)
    print(f"[detect] finished in {(time.time() - T) / 60:.1f} min -> {out / 'detections'}", flush=True)


if __name__ == "__main__":
    main()
