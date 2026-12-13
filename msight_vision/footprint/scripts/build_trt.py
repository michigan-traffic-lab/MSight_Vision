"""Build the TensorRT engine of the detector's image network for this GPU ahead of time, and optionally check it
against PyTorch on real frames (footprint/trt.py explains engines, precisions and the cache).

usage: python -m msight_vision.footprint.scripts.build_trt [--ckpt models/footprint_yolo26x_p2_anchor.pt] [--precision auto|fp16|bb32|fp32|int8]
       [--force] [--video <a clip .mp4> --model-json <its camera's model.json>]
       int8 also needs --site <site.json> --calib-input <folders with the site's clips> (calibration frames)
The check runs PyTorch fp32 and TensorRT on the first 20 frames (7 views each) and reports the share of PyTorch
detections with a TensorRT detection of the same class within 3 fisheye px, and the time per camera frame.
--backends / --save / --ref split the check over two machines (e.g. PyTorch on one GPU, TensorRT on another).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from msight_vision.footprint import trt, video_io
from msight_vision.footprint.camera import load_model_json
from msight_vision.footprint.detector import CameraDetector, CameraViews, FootprintNet, TRTDense


def compare(ckpt, weights_dir, eng, video, model_json, n=20, backends=("pytorch_fp32", "tensorrt"), save=None, ref=None):
    """Detections of TensorRT vs PyTorch fp32 on the first n frames of a video, and the time per camera frame."""
    import cv2
    cam = load_model_json(model_json)
    net = FootprintNet(ckpt, weights_dir, trt.N_VIEWS)
    det = CameraDetector(net, cam)
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < n:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(det.views(img))
    res = json.loads(Path(ref).read_text()) if ref else {}
    gpu = torch.cuda.get_device_name()
    for name in backends:                               # one at a time: the PyTorch image network is freed first
        if name == "tensorrt":
            net.dense.m.cpu()
            torch.cuda.empty_cache()
            net.trt = TRTDense(eng)
        net.graph = None
        outs = [det(v) for v in frames]                 # warm-up + results
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for v in frames:
            det(v)
        torch.cuda.synchronize()
        res[name] = dict(dets=outs, ms=(time.perf_counter() - t0) / len(frames) * 1000, gpu=gpu)
    if save:
        Path(save).write_text(json.dumps({k: v for k, v in res.items() if k in backends}))
    for k, v in res.items():
        print(f"{k} on {v['gpu']}: {v['ms']:.1f} ms per camera frame (7 views, network only)")
    if "pytorch_fp32" in res and "tensorrt" in res:
        a, b = res["pytorch_fp32"]["dets"], res["tensorrt"]["dets"]
        d = []
        for fa, fb in zip(a, b):
            for x in fa:
                same = [np.hypot(x["fisheye_px"][0] - y["fisheye_px"][0], x["fisheye_px"][1] - y["fisheye_px"][1])
                        for y in fb if y["family"] == x["family"]]
                d.append(min(same) if same else np.inf)
        d = np.array(d)
        ok = d < 3
        print(f"detections: PyTorch fp32 {sum(map(len, a))}, TensorRT {sum(map(len, b))}; {int(ok.sum())} of PyTorch's "
              f"({ok.mean():.1%}) have a TensorRT detection of the same class within 3 fisheye px; contact point "
              f"difference median {np.median(d[ok]):.2f} px, 99th percentile {np.percentile(d[ok], 99):.2f} px")


def site_calibration(net, site_json, inputs, per_camera=20):
    """INT8 calibration inputs for a one-camera (7-view) engine: per_camera frames spread over each camera's clips."""
    site = json.loads(Path(site_json).read_text())
    clips = video_io.find_clips(inputs)
    out = []
    for s, c in site["cameras"].items():
        cs = [x for x in clips if x[0] == s]
        if not cs:
            continue
        cv = CameraViews(load_model_json(Path(site_json).parent / c["model"]), net.vw)
        for k in np.linspace(0, len(cs) - 1, per_camera).astype(int):
            _, mp4, js, _, _ = cs[k]
            for i, (ts, img) in enumerate(video_io.frames(mp4, js)):
                if i == 150:                                     # mid-clip
                    out.append(net.preprocess(cv.views(img)).cpu().numpy())
                    break
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="models/footprint_yolo26x_p2_anchor.pt")
    ap.add_argument("--weights-dir", default="models", help="folder with the base yolo26x.pt")
    ap.add_argument("--engine-dir", help="engine cache (default: engines/ next to the checkpoint)")
    ap.add_argument("--precision", default="auto", choices=["auto", "fp16", "bb32", "fp32", "int8"])
    ap.add_argument("--site", help="int8: site.json of the cameras to calibrate on")
    ap.add_argument("--calib-input", nargs="+", help="int8: folders / files with the site's mp4 + json clips")
    ap.add_argument("--force", action="store_true", help="rebuild even if a matching engine exists")
    ap.add_argument("--video")
    ap.add_argument("--model-json")
    ap.add_argument("--backends", default="pytorch_fp32,tensorrt", help="which to run in the check")
    ap.add_argument("--save", help="write the check's detections / timings to this json")
    ap.add_argument("--ref", help="a json saved with --save elsewhere, used as the reference")
    a = ap.parse_args()
    print(f"GPU {torch.cuda.get_device_name()} (sm{''.join(map(str, torch.cuda.get_device_capability()))}), "
          f"precision {a.precision} -> {trt.auto_precision() if a.precision == 'auto' else a.precision}")
    eng = None
    if "tensorrt" in a.backends.split(",") or not a.video:
        net = FootprintNet(a.ckpt, a.weights_dir, trt.N_VIEWS, graph=False)
        calib, tag = None, ""
        if a.precision == "int8":
            assert a.site and a.calib_input, "int8 needs --site and --calib-input (videos of the site to calibrate on)"
            calib, tag = (lambda: site_calibration(net, a.site, a.calib_input)), Path(a.site).resolve().parent.name
        eng = trt.engine_for(net, a.ckpt, a.precision, a.force, calib=calib, tag=tag, engine_dir=a.engine_dir)
        print("engine:", eng)
        del net
        torch.cuda.empty_cache()
    if a.video:
        compare(a.ckpt, a.weights_dir, eng, a.video, a.model_json, backends=a.backends.split(","), save=a.save, ref=a.ref)


if __name__ == "__main__":
    main()
