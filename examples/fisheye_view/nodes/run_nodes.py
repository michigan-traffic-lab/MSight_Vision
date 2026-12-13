## python run_nodes.py --speed 0.15
"""The fisheye pipeline as MSight nodes on this machine, on recorded frames:

    replay_source --images--> footprint_detection --detections--> multicam_fuser --fused--> sort_tracker (GeoTracker)
                                                                                    --tracked--> track_recorder

Every node is its own process, started with the same commands and config files as a deployment. They talk through
the Redis server at MSIGHT_REDIS_MESSAGE_BROKER_HOST/PORT; with --mini-broker the stand-in of mini_broker.py is
started here instead, for a machine without a Redis server. Output: <out>/tracks.csv, <out>/tracks_timing.csv and
one log per node.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = "data/mcity_2023-10-13"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", "-i", nargs="+", default=[f"gs_mcity_1={DATA}/gs_mcity_1", f"gs_mcity_2={DATA}/gs_mcity_2"])
    ap.add_argument("--start", type=float)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed relative to real time")
    ap.add_argument("--jpeg-quality", type=int, help="send JPEG frames of this quality instead of raw pixels")
    ap.add_argument("--out", "-o", type=Path, default=HERE / "out" / "live")
    ap.add_argument("--det-configs", "-dc", default="fisheye_view_config.yaml", help="the detection node's configuration")
    ap.add_argument("--mini-broker", action="store_true", help="start mini_broker.py on the broker port")
    ap.add_argument("--load-wait", type=float, default=60, help="seconds to let the detector load before replay")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("MSIGHT_EDGE_DEVICE_NAME", "local")
    env.setdefault("PYTHONUNBUFFERED", "1")
    port = int(env.get("MSIGHT_REDIS_MESSAGE_BROKER_PORT", 6379))

    broker = None
    if args.mini_broker:             # its own process: it must keep up with the nodes
        broker = subprocess.Popen([sys.executable, "mini_broker.py", "--port", str(port)], cwd=HERE)
        time.sleep(1)

    scripts = Path(sys.executable).parent / "Scripts" if os.name == "nt" else Path(sys.executable).parent
    exe = lambda name: str(scripts / name)
    py = sys.executable
    replay = [py, "replay_source.py", "-n", "replay", "-pt", "images", "-sn", "replay", "--speed", str(args.speed),
              "--input", *args.input]
    for key in ("start", "duration", "jpeg_quality"):
        if getattr(args, key) is not None:
            replay += [f"--{key.replace('_', '-')}", str(getattr(args, key))]
    nodes = [                        # consumers first: Redis pub/sub does not keep messages for late subscribers
        ("recorder", [py, "track_recorder.py", "-n", "recorder", "-st", "tracked", "--out", str(args.out / "tracks.csv")]),
        ("tracker", [exe("msight_launch_sort_tracker"), "-n", "tracker", "-st", "fused", "-pt", "tracked",
                     "--tracking-configs", "tracking_config.yaml"]),
        ("fuser", [exe("msight_launch_multicam_fuser"), "-n", "fuser", "-st", "detections", "-pt", "fused",
                   "-sn", "fusion", "--fusion-config", "fusion_config.yaml"]),
        ("detector", [exe("msight_launch_footprint_detection"), "-n", "detector", "-st", "images",
                      "-pt", "detections", "--det-configs", str(args.det_configs)]),
    ]
    procs = {}
    try:
        for name, cmd in nodes:
            procs[name] = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=open(args.out / f"{name}.log", "w"),
                                           stderr=subprocess.STDOUT)
            print(f"[run] started {name}")
        time.sleep(args.load_wait)
        dead = [n for n, p in procs.items() if p.poll() is not None]
        if dead:
            raise RuntimeError(f"node(s) {dead} exited during start-up: see their logs in {args.out}")
        t0 = time.time()
        source = subprocess.Popen(replay, cwd=HERE, env=env, stdout=open(args.out / "replay.log", "w"),
                                  stderr=subprocess.STDOUT)
        procs["replay"] = source
        print("[run] replay started")
        source.wait()
        print(f"[run] replay finished after {time.time() - t0:.0f} s; draining")
        timing = args.out / "tracks_timing.csv"
        size = -1
        while timing.stat().st_size != size:                 # until the recorder has been quiet for 10 s
            size = timing.stat().st_size
            time.sleep(10)
    finally:
        for name, p in procs.items():
            if p.poll() is None:
                p.terminate()
        if broker is not None:
            broker.terminate()
        print(f"[run] nodes stopped; output in {args.out}")


if __name__ == "__main__":
    main()
