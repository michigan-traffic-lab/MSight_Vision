"""Build (or find) the TensorRT engine of the detector's dense part for the GPU this runs on.

A TensorRT engine only runs on the GPU model (compute capability) and TensorRT version it was built with, so engines
are built on the target machine, once, and cached in an engines folder (default: weights/engines/, next to the
checkpoint) with a name that says what they are for:
  <checkpoint>_<gpu>_sm<major><minor>_trt<version>_<precision>_b<views>.engine
e.g. footprint_yolo26x_p2_anchor_rtx3080ti_sm86_trt10.13.3.9_fp16_b7.engine. scripts/detect.py --backend trt calls
engine_for() and builds one when none matches; scripts/build_trt.py builds one ahead of time and checks it.

Precision is chosen from the GPU:
  compute capability >= 7.0 (Volta and newer: tensor cores, e.g. RTX 20xx/30xx/40xx, A100, H100)  -> fp16
     (normalization layers kept in fp32; if the fp16 engine overflows on a test frame, the image network is kept in
      fp32 as well: "bb32")
  older GPUs (no fast fp16)                                                                          -> fp32
--precision overrides it. The engine's workspace is capped at a quarter of the GPU's free memory (max 4 GB).
int8 (--precision int8, tensor-core GPUs): post-training quantization of the image network (the YOLO part) to INT8,
explicit Q/DQ nodes inserted by NVIDIA ModelOpt (pip install "nvidia-modelopt[onnx]"), calibrated on views of the
site's own videos (detect.py passes them; about 40 frames per camera); the decoder-side layers stay in fp16, so the
contact points keep their precision. The engine name then carries the site (calibration data): ..._int8-<site>_b...
Check its accuracy before trusting it (the README lists what was measured).
"""
import copy
import re
import time
from pathlib import Path

import torch
import torch.nn as nn

N_VIEWS = 7


def gpu_tag():
    name = torch.cuda.get_device_name()
    slug = re.sub(r"[^a-z0-9]+", "", name.lower().replace("nvidia", "").replace("geforce", ""))
    cc = "".join(map(str, torch.cuda.get_device_capability()))
    return slug, cc


def auto_precision():
    return "fp16" if torch.cuda.get_device_capability()[0] >= 7 else "fp32"


def engine_path(ckpt, precision, n_views=N_VIEWS, tag="", engine_dir=None):
    import tensorrt as trt
    slug, cc = gpu_tag()
    p = f"{precision}-{tag}" if tag else precision
    d = Path(engine_dir) if engine_dir else Path(ckpt).resolve().parent / "engines"
    return d / f"{Path(ckpt).stem}_{slug}_sm{cc}_trt{trt.__version__}_{p}_b{n_views}.engine"


# ------------------------------------------------------------------------------------------------ mixed precision
class Norm32(nn.Module):
    """A normalization layer kept in fp32 inside an fp16 network (its statistics overflow in fp16)."""

    def __init__(self, m):
        super().__init__()
        self.m = m.float()

    def forward(self, x):
        return self.m(x.float()).to(x.dtype)


def norms_fp32(module):
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.GroupNorm, nn.LayerNorm)):
            setattr(module, name, Norm32(child))
        elif not isinstance(child, Norm32):
            norms_fp32(child)


def quantize_int8(onnx_fp32, onnx_q, calib):
    """ModelOpt post-training INT8 quantization of the ONNX (Q/DQ nodes) on calibration inputs calib (N, 3, H, W)
    float32; the head's layers (decoder features, value projections) are left out and run in fp16."""
    from modelopt.onnx.quantization import quantize
    quantize(onnx_path=str(onnx_fp32), quantize_mode="int8", calibration_data=calib, calibration_method="entropy",
             output_path=str(onnx_q), nodes_to_exclude=[r"/head/.*"], high_precision_dtype="fp16")


def build(net, onnx_path, eng_path, precision, calib=None):
    """Dense -> ONNX -> TensorRT (strongly typed: each layer runs in the dtype the ONNX gives it)."""
    import tensorrt as trt
    Hin, Win = net.inp_hw
    x = torch.rand(net.n, 3, int(Hin), int(Win), device="cuda")
    m = net.dense
    if precision in ("fp16", "bb32"):
        m = copy.deepcopy(net.dense).half()
        norms_fp32(m)
        if precision == "bb32":                     # image network + adapters / projections in fp32
            m.m.float()                             # Dense casts its input to the image network's dtype
            for mod in [m.head.proj] + ([m.head.adapters] if m.head.adapters is not None else []) \
                    + ([m.head.p2_fuse] if getattr(m.head, "p2", False) else []):
                mod.float()
        x = x.half()
    Path(eng_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"exporting ONNX -> {onnx_path}", flush=True)
    with torch.no_grad():
        torch.onnx.export(m, (x,), str(onnx_path), opset_version=18, dynamo=False, do_constant_folding=True)
    del m
    torch.cuda.empty_cache()
    if precision == "int8":
        q = Path(onnx_path).with_suffix(".int8.onnx")
        print(f"INT8 calibration on {len(calib)} views ...", flush=True)
        quantize_int8(onnx_path, q, calib)
        Path(onnx_path).unlink(missing_ok=True)
        onnx_path = q
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    nw = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    p = trt.OnnxParser(nw, log)
    if not p.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError("; ".join(str(p.get_error(i)) for i in range(p.num_errors)))
    cfg = b.create_builder_config()
    free, _ = torch.cuda.mem_get_info()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(min(4 << 30, free // 4)))
    print(f"building the {precision} engine for {torch.cuda.get_device_name()} (a few minutes) ...", flush=True)
    t0 = time.time()
    ser = b.build_serialized_network(nw, cfg)
    if ser is None:
        raise RuntimeError("TensorRT engine build failed")
    Path(eng_path).write_bytes(bytes(ser))
    Path(onnx_path).unlink(missing_ok=True)
    print(f"engine -> {eng_path} ({time.time() - t0:.0f} s)", flush=True)


def engine_for(net, ckpt, precision="auto", force=False, calib=None, tag="", engine_dir=None):
    """Path of a working engine for this GPU (built if missing). With precision auto and an fp16 engine whose outputs
    overflow (non-finite) on a probe input, falls back to bb32. int8: calib() returns the calibration inputs."""
    from .detector import TRTDense
    prec = auto_precision() if precision == "auto" else precision
    eng = engine_path(ckpt, prec, net.n, tag if prec == "int8" else "", engine_dir)
    if force or not eng.exists():
        build(net, eng.with_suffix(".onnx"), eng, prec, calib() if prec == "int8" else None)
    if precision == "auto" and prec == "fp16":
        x = torch.rand(net.n, 3, *map(int, net.inp_hw), device="cuda")
        if any((~torch.isfinite(t)).any() for t in TRTDense(eng)(x)):
            print("fp16 engine overflows: rebuilding with the image network in fp32 (bb32)")
            eng = engine_path(ckpt, "bb32", net.n, engine_dir=engine_dir)
            if force or not eng.exists():
                build(net, eng.with_suffix(".onnx"), eng, "bb32")
    return eng
