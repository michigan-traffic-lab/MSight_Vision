"""Frame sources of the fisheye pipeline example: (capture time, BGR frame) in time order for one camera.

Two recording formats are read, chosen by what the folder holds:
  clips     <name>.mp4 + <name>.json pairs (the MSight VideoData record: "capture_timestamps", one epoch time per
            frame), as the SIP cameras are archived
  stream    files of concatenated JSON records {"event_timestamp": epoch s, "data": base64 JPEG, ...}, as the Mcity
            cameras were archived in 2023 (several files can cover the same time: their records are merged by time)
"""
import base64
import heapq
import json
from pathlib import Path

import cv2
import numpy as np


def _clip_frames(mp4, js):
    meta = json.loads(Path(js).read_text())
    stamps = meta["capture_timestamps"]
    cap = cv2.VideoCapture(str(mp4))
    for ts in stamps:
        ok, img = cap.read()
        if not ok:
            break
        yield float(ts), img
    cap.release()


def _stream_records(path):
    """(event_timestamp, base64 JPEG) of one stream file, in file order."""
    text = Path(path).read_text(encoding="utf-8")
    decoder, i, n = json.JSONDecoder(), 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        rec, i = decoder.raw_decode(text, i)
        yield float(rec["event_timestamp"]), rec["data"]


def frames(folder, start=None, end=None):
    """(ts, BGR image) of every frame in the folder with start <= ts <= end, in time order."""
    folder = Path(folder)
    mp4s = sorted(folder.glob("*.mp4"))
    if mp4s:
        for mp4 in mp4s:
            for ts, img in _clip_frames(mp4, mp4.with_suffix(".json")):
                if (start is None or ts >= start) and (end is None or ts <= end):
                    yield ts, img
        return
    files = sorted(p for p in folder.iterdir() if p.is_file())
    if not files:
        raise FileNotFoundError(f"no recordings in {folder}")
    for ts, data in heapq.merge(*[_stream_records(f) for f in files], key=lambda r: r[0]):
        if start is not None and ts < start:
            continue
        if end is not None and ts > end:
            break
        img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            yield ts, img


def merged(folders, start=None, end=None):
    """(ts, sensor, BGR image) of all cameras ({sensor: folder}) in capture-time order."""
    order = sorted(folders)

    def tagged(sensor):
        for ts, img in frames(folders[sensor], start, end):
            yield ts, sensor, img

    yield from heapq.merge(*[tagged(s) for s in order], key=lambda r: (r[0], order.index(r[1])))
