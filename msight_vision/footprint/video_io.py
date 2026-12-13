"""Input clips: <name>.mp4 + <name>.json with the same name.

The json is the MSight recorder's VideoData record; the fields used are
  sensor_name          the camera, e.g. "gs_main_stadium1" (falls back to the clip's parent folder name)
  capture_timestamps   one epoch time (s) per video frame, in frame order
(older recordings carry "timestrings", local ISO times, instead; both are accepted).
A video with more frames than timestamps (or fewer) is used up to the shorter of the two, with a warning.
"""
import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2

TZ = ZoneInfo("America/Detroit")


def clip_meta(json_path):
    """(sensor name, [frame timestamps]) of one clip."""
    m = json.loads(Path(json_path).read_text())
    sensor = m.get("sensor_name") or Path(json_path).parent.name
    if "capture_timestamps" in m:
        ts = [float(t) for t in m["capture_timestamps"]]
    elif "timestrings" in m:
        ts = [dt.datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp() for s in m["timestrings"]]
    else:
        raise ValueError(f"{json_path}: no capture_timestamps / timestrings")
    return sensor, ts


def find_clips(inputs):
    """All (sensor, mp4, json, first ts, last ts) under the given files / folders (recursive), sorted by camera, time.
    Clips whose mp4 or json is missing are skipped with a warning."""
    jsons = []
    for p in map(Path, inputs):
        if p.is_dir():
            jsons += sorted(p.rglob("*.json"))
        elif p.suffix == ".mp4":
            jsons.append(p.with_suffix(".json"))
        elif p.suffix == ".json":
            jsons.append(p)
    out = []
    for js in jsons:
        mp4 = js.with_suffix(".mp4")
        if not (js.exists() and mp4.exists()):
            print(f"[warn] skipping {js.stem}: needs both {mp4.name} and {js.name}")
            continue
        try:
            sensor, ts = clip_meta(js)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            print(f"[warn] skipping {js}: {e}")
            continue
        if ts:
            out.append((sensor, mp4, js, ts[0], ts[-1]))
    return sorted(out, key=lambda c: (c[0], c[3]))


def frames(mp4, json_path, t0=None, t1=None, every=1):
    """Yields (timestamp, BGR frame) of one clip, frames with t0 <= ts <= t1 only, every `every`-th frame."""
    _, ts = clip_meta(json_path)
    cap = cv2.VideoCapture(str(mp4))
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i >= len(ts):
            print(f"[warn] {Path(mp4).name}: more frames than timestamps ({len(ts)}); the rest is ignored")
            break
        t = ts[i]
        if (t0 is None or t >= t0) and (t1 is None or t <= t1) and i % every == 0:
            ok, img = cap.retrieve()
            if ok:
                yield t, img
        i += 1
    if i < len(ts):
        print(f"[warn] {Path(mp4).name}: {i} frames but {len(ts)} timestamps; used the first {i}")
    cap.release()
