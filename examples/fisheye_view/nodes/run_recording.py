## python run_recording.py --input gs_mcity_1=data/mcity_2023-10-13/gs_mcity_1 gs_mcity_2=data/mcity_2023-10-13/gs_mcity_2
"""The pipeline of main.py on raw camera recordings (mp4 + json clips or stream files), with a check against RTK.

Frames of all cameras are taken in capture-time order; as in the fuser node, each camera keeps its latest frame and
the fuser runs once every present camera has a new one. Writes
  <out>/pipeline.mp4   per fuser call: every camera's frame with its detections, and the tracks on a ground plot
  <out>/tracks.csv     track_id, t, lat, lon, east_m, north_m, category, confidence, speed_mps, heading_deg,
                       source_sensor, fuser_id
  <out>/report.json    counts, timing and, with --gt, the distance from each ground-truth position to the nearest
                       track of its kind
--gt takes RTK ground truth (JSON lists of {"timestamp", "objs": [{"lat", "lon"}]}); --gt-lag is how many seconds the
frames' time stamps are behind the scene they show (a recording stamped on arrival, after the camera's stream delay).
"""
import argparse
import bisect
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import sources
import vis
from msight_vision import YoloViewFootprintDetector, GeoTracker, LocmapLocalizer, MultiCamFootprintFuser
from msight_vision.multicam.local_frame import LocalFrame

HERE = Path(__file__).resolve().parent


def resolve(path, base):
    path = Path(path)
    return path if path.is_absolute() else (base / path).resolve()


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f), Path(path).resolve().parent


class GroundTruth:
    """One ground-truth object's positions over time; at(ts) is the sample nearest in time, if within max_dt."""

    def __init__(self, path, lag=0.0, max_dt=0.15):
        rows = [(float(r["timestamp"]), float(r["objs"][0]["lat"]), float(r["objs"][0]["lon"]))
                for r in json.loads(Path(path).read_text()) if r.get("objs")]
        rows.sort()
        self.label, self.lag, self.max_dt = Path(path).stem, lag, max_dt
        self.vru = self.label.startswith("ped")
        self.t = [r[0] for r in rows]
        self.rows = rows

    def at(self, ts):
        ts = ts - self.lag
        i = bisect.bisect_left(self.t, ts)
        best = min((j for j in (i - 1, i) if 0 <= j < len(self.t)), key=lambda j: abs(self.t[j] - ts), default=None)
        if best is None or abs(self.t[best] - ts) > self.max_dt:
            return None
        return self.rows[best][1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", "-i", nargs="+", required=True, metavar="SENSOR=FOLDER", help="each camera's recordings")
    ap.add_argument("--det-configs", "-dc", type=Path, default=HERE / "fisheye_view_config.yaml")
    ap.add_argument("--fusion-config", "-fc", type=Path, default=HERE / "fusion_config.yaml")
    ap.add_argument("--tracking-configs", "-tc", type=Path, default=HERE / "tracking_config.yaml")
    ap.add_argument("--out", "-o", type=Path, default=HERE / "out", help="output folder")
    ap.add_argument("--start", type=float, help="first capture time (epoch s)")
    ap.add_argument("--duration", type=float, help="seconds from --start (or from the first frame)")
    ap.add_argument("--gt", nargs="*", default=[], type=Path,
                    help="ground-truth JSON files (one object each; a file named ped* is a pedestrian)")
    ap.add_argument("--gt-lag", type=float, default=0.0, help="seconds the frame time stamps are behind the scene")
    ap.add_argument("--no-video", action="store_true", help="skip pipeline.mp4")
    args = ap.parse_args()
    folders = dict(item.split("=", 1) for item in args.input)
    sensors = sorted(folders)

    ### site: every camera's calibration model.json and locmap.npz
    det_cfg, det_dir = load_yaml(args.det_configs)
    site_path = resolve(det_cfg["site"], det_dir)
    site = json.loads(site_path.read_text(encoding="utf-8"))
    frame = LocalFrame(*site["origin"])
    models = {s: resolve(site["cameras"][s]["model"], site_path.parent) for s in sensors}
    locmaps = {s: resolve(site["cameras"][s]["locmap"], site_path.parent) for s in sensors}

    ### initialize detector
    m = det_cfg["model_config"]
    detector = YoloViewFootprintDetector(
        ckpt_path=resolve(m["ckpt_path"], det_dir), cameras=models,
        weights_dir=resolve(m["weights_dir"], det_dir) if m.get("weights_dir") else None,
        views=None if m.get("all_views") else {s: v for s, v in (site.get("views") or {}).items() if s in sensors},
        min_score=m.get("min_score", 0.35), min_valid=m.get("min_valid", 0.5), backend=m.get("backend", "torch"),
        precision=m.get("precision", "auto"), class_ids=m.get("class_ids"),
        merge_radius_m=m.get("merge_radius_m"))          # the fuser wants every view's detections: no merge by default

    ### initialize localizers
    localizers = {s: LocmapLocalizer(locmaps[s]) for s in sensors}

    ### initialize fuser
    fus_cfg, _ = load_yaml(args.fusion_config)
    f = fus_cfg.get("fuser_config") or {}
    fuser = MultiCamFootprintFuser(locmaps, min_score=f.get("min_score", 0.35), **(f.get("params") or {}))
    absent_s = f.get("absent_s", 1.1)

    ### initialize tracker
    trk_cfg, _ = load_yaml(args.tracking_configs)
    t = dict(trk_cfg["tracker_config"])
    t.pop("class_name", None)
    t.pop("restart_gap_s", None)          # the recording has no gaps
    t.update(t.pop("params", None) or {})
    tracker = GeoTracker(**t)

    ### visualization
    args.out.mkdir(parents=True, exist_ok=True)
    cams = {s: (float(np.load(locmaps[s])["cam_lat"]), float(np.load(locmaps[s])["cam_lon"])) for s in sensors}
    panel = vis.GroundPanel(frame, cams)
    view_size = (960, 720)
    writer = None
    gts = [GroundTruth(p, args.gt_lag) for p in args.gt]
    gt_err = {g.label: [] for g in gts}

    start = args.start
    end = None if args.duration is None or start is None else start + args.duration
    latest, buffer, last_seen = {}, {}, {}
    stats = dict(frames=0, calls=0, detections=0, fused=0, tracked=0)
    seconds = dict(detect=0.0, localize=0.0, fuse=0.0, track=0.0)
    track_ids = set()
    csv = open(args.out / "tracks.csv", "w")
    csv.write("track_id,t,lat,lon,east_m,north_m,category,confidence,speed_mps,heading_deg,source_sensor,fuser_id\n")
    t_run = time.time()
    for ts, sensor, img in sources.merged(folders, start, end):
        if start is None:
            start = ts
            end = None if args.duration is None else start + args.duration
        if end is not None and ts > end:
            break
        ## detection
        t0 = time.time()
        result = detector.detect(img, ts, "fisheye", sensor)
        t1 = time.time()
        ## localization
        localizers[sensor].localize(result)
        result.object_list = [o for o in result.object_list if o.lat is not None and o.lon is not None]
        t2 = time.time()
        seconds["detect"] += t1 - t0
        seconds["localize"] += t2 - t1
        stats["frames"] += 1
        stats["detections"] += len(result.object_list)
        latest[sensor] = (img, result)
        buffer[sensor], last_seen[sensor] = result, ts
        present = [c for c in last_seen if ts - last_seen[c] <= absent_s]
        if not all(buffer.get(c) is not None for c in present):
            continue
        ## fusion
        now = max(float(buffer[c].timestamp) for c in present)
        t0 = time.time()
        fused = fuser.fuse({c: buffer[c] for c in present}, now)
        buffer = {}
        t1 = time.time()
        ## tracking
        tracked = tracker.track(fused, timestamp=now)
        t2 = time.time()
        seconds["fuse"] += t1 - t0
        seconds["track"] += t2 - t1
        stats["calls"] += 1
        stats["fused"] += len(fused)
        stats["tracked"] += len(tracked)
        for p in tracked:
            track_ids.add(p.traj_id)
            e, n = frame.to_enu(p.x, p.y)
            csv.write(f"{p.traj_id},{now!r},{float(p.x)!r},{float(p.y)!r},{e:.3f},{n:.3f},{int(p.category)},"
                      f"{p.confidence:.3f},{'' if p.speed is None else format(p.speed, '.2f')},"
                      f"{'' if p.heading is None else format(p.heading, '.1f')},{p.source_sensor or ''},"
                      f"{'' if p.fuser_id is None else p.fuser_id}\n")
        ## ground truth
        gt_now = []
        for g in gts:
            pos = g.at(now)
            if pos is None:
                continue
            gt_now.append((g.label, *pos))
            en = frame.to_enu(*pos)
            if np.hypot(*en) > panel.radius * 0.75:          # outside the cameras' accurate zone
                continue
            same = [p for p in tracked if (int(p.category) != 0) == g.vru]
            gt_err[g.label].append(min((float(np.linalg.norm(frame.to_enu(p.x, p.y) - en)) for p in same),
                                       default=float("inf")))
        ## visualization
        if not args.no_video:
            tiles = [vis.draw_detections(*latest[s], s, view_size) if s in latest
                     else np.zeros((view_size[1], view_size[0], 3), np.uint8) for s in sensors]
            canvas = np.hstack(tiles + [panel.render(now, tracked, gt_now)])
            cv2.putText(canvas, f"t = {now - start:6.1f} s", (canvas.shape[1] - 700, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(args.out / "pipeline.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0,
                                         (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)
        if stats["calls"] % 50 == 0:
            print(f"[pipeline] {stats['calls']} fuser calls, {stats['frames']} frames, "
                  f"{stats['frames'] / (time.time() - t_run):.1f} camera frames/s", flush=True)
    csv.close()
    if writer is not None:
        writer.release()

    report = dict(stats, tracks=len(track_ids), run_seconds=round(time.time() - t_run, 1),
                  ms_per_camera_frame={k: round(1000 * seconds[k] / max(stats["frames"], 1), 1) for k in ("detect", "localize")},
                  ms_per_fuser_call={k: round(1000 * seconds[k] / max(stats["calls"], 1), 2) for k in ("fuse", "track")})
    for label, errs in gt_err.items():
        e = np.array(errs)
        if len(e):
            found = e[e < 3.0]                  # a track of its kind within 3 m of the ground-truth position
            report[f"gt_{label}"] = dict(samples=int(len(e)), tracked_within_3m=round(float(len(found) / len(e)), 3),
                                         median_m=round(float(np.median(found)), 2) if len(found) else None,
                                         p95_m=round(float(np.percentile(found, 95)), 2) if len(found) else None)
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
