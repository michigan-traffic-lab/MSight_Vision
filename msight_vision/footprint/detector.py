"""Deployment inference: one or more cameras' upright views as one batch -> road users in fisheye pixels.

The network (model.py) runs in two fixed-shape parts:
  dense   image network -> decoder features -> heatmap, box codes, and every attention layer's value maps.
          Runs in PyTorch, or as a TensorRT engine (trt.py builds one per GPU).
  post    heatmap peaks (fixed k per view) -> query boxes -> decoder. Captured once as a CUDA graph and replayed.
Fixed shapes (k peaks per view, padded) are what make the CUDA graph and the TensorRT engine possible; the results
equal the training code's evaluation path (targets.run_views) up to float rounding.
Output per detection (fisheye pixel coordinates, independent of how the views were cut; INTERFACES.md section 1):
  dict(family, score (heat peak), valid (probability of a real road user), view, fisheye_px (contact point),
       corners (4 x 2 footprint corners; pedestrians: [head]), cov_g (2x2 contact covariance in camera-height
       units squared, axes east / north), box_view (the query box in view px))
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import model as FM
from .camera import ViewCamera, layout

FAMILY = {0: "vehicle", 1: "two_wheeler", 2: "pedestrian"}
EDGE_PX = 2.0           # a detection whose box touches a view's edge is cut by it; another view holds it whole


def yolo_features(model, x, p2=False):
    """The Detect layer's inputs (with p2 the stride-4 map first), running the layers as ultralytics does."""
    y = []
    for m in model.model:
        if m.f != -1:
            x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
        x = m(x)
        y.append(x)
    return ([y[FM.P2_LAYER]] if p2 else []) + list(x)


class Dense(nn.Module):
    """RGB view batch in [0, 1] (B, 3, H, W) -> heat, box codes, decoder values, attention value maps."""

    def __init__(self, net, head):
        super().__init__()
        self.m = net.tune
        self.m.model[-1].forward = lambda x: x          # stop at the Detect layer's inputs
        self.p2 = getattr(net, "p2", False)
        self.head = head
        self.attn = [m for m in head.modules() if isinstance(m, FM.MSDeformAttn)]

    def forward(self, x):
        fd = self.head.proj[0][0].weight.dtype          # mixed-precision engines: each stage in its own dtype
        cd = self.head.cand.heat.weight.dtype
        x = x.to(next(self.m.parameters()).dtype)       # bb32 engines: fp16 input, fp32 image network
        feats = [f.to(fd) for f in yolo_features(self.m, x, self.p2)]
        values = [v.to(cd) for v in self.head.features(feats)]
        heat, box = self.head.cand(values[0])
        pre = [p for a in self.attn for p in a.project(values)]
        return (heat, box, *values, *pre)


class Post(nn.Module):
    """Dense outputs -> the decoder's last-layer outputs for k query slots per view (fixed shapes)."""

    def __init__(self, head, k, pad_top, inp_hw, img_wh, thr=0.15):
        super().__init__()
        self.head, self.k, self.pad_top, self.inp_hw, self.img_wh, self.thr = head, k, pad_top, inp_hw, img_wh, thr
        self.attn = [m for m in head.modules() if isinstance(m, FM.MSDeformAttn)]

    def forward(self, heat, box, M, values, pre):
        S = FM.CandidateHead.STRIDE
        p = torch.sigmoid(heat)
        p = p * ((p == F.max_pool2d(p, 3, 1, 1)) & (p > self.thr))          # local maxima above thr
        B, C, H, W = p.shape
        sc, idx = p.reshape(B, -1).topk(self.k, dim=1)   # reshape: heat may be non-contiguous (e.g. channels_last)
        fam, rem = idx // (H * W), idx % (H * W)
        gy, gx = rem // W, rem % W
        uv = torch.stack([gx.float() * S + S / 2, gy.float() * S + S / 2 - self.pad_top], -1)
        code = box.flatten(2).gather(2, rem[:, None, :].expand(B, 4, self.k)).transpose(1, 2)
        boxes = FM.CandidateHead.decode_box(uv, code)
        pad = sc <= 0
        pad[:, 0] = False                               # never a fully masked attention row
        for i, a in enumerate(self.attn):
            a.pre = pre[len(values) * i:len(values) * (i + 1)]
        try:
            o = self.head(None, self.pad_top, self.inp_hw, boxes, fam, sc, M, self.img_wh, pad, values=list(values))[-1]
        finally:
            for a in self.attn:
                a.pre = None
        return o["centre"], o["aux"], o["valid"], o["cov_L"], sc, fam, pad, boxes


class TRTDense:
    """A TensorRT engine of Dense (trt.py): outputs in Dense's order, written into tensors allocated once."""

    def __init__(self, path):
        import tensorrt as trt
        self.rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.eng = self.rt.deserialize_cuda_engine(Path(path).read_bytes())
        if self.eng is None:
            raise RuntimeError(f"{path}: cannot load the engine (built for another GPU / TensorRT version? rebuild it)")
        self.ctx = self.eng.create_execution_context()
        self.inp, self.outs = None, []
        self.stream = torch.cuda.Stream()                # TensorRT runs best on a non-default stream
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        for i in range(self.eng.num_io_tensors):
            nm = self.eng.get_tensor_name(i)
            if self.eng.get_tensor_mode(nm) == trt.TensorIOMode.INPUT:
                self.inp = (nm, dt[self.eng.get_tensor_dtype(nm)])
            else:
                t = torch.empty(tuple(self.ctx.get_tensor_shape(nm)), dtype=dt[self.eng.get_tensor_dtype(nm)], device="cuda")
                self.outs.append(t)
                self.ctx.set_tensor_address(nm, t.data_ptr())

    def __call__(self, x):
        x = x.to(self.inp[1]).contiguous()
        self.ctx.set_tensor_address(self.inp[0], x.data_ptr())
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        cur.wait_stream(self.stream)
        self._x = x                                     # keep alive until the stream is done
        return [o.float() if o.dtype != torch.float32 else o for o in self.outs]


class FootprintNet:
    """The network for a fixed number of views per call (n_views), PyTorch or TensorRT dense part + CUDA graph post."""

    def __init__(self, ckpt, weights_dir, n_views, engine=None, graph=True):
        """ckpt: the detector checkpoint; weights_dir: the folder with the base yolo26x.pt (the network definition is
        read from it)."""
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        self.vw = a.get("view_width", 640)
        self.k = a.get("peaks", 60)
        self.head = FM.build_head(a).cuda().eval()
        self.head.load_state_dict(ck["head"])
        self.L = len(a["in_ch"])                        # decoder levels
        net = FM.load_backbone(ck, weights_dir, imgsz=self.vw)
        probe = np.zeros((self.vw, self.vw, 3), np.uint8)
        with torch.no_grad():                           # letterbox geometry of a view (square views: no padding)
            _, _, self.pad_top, self.inp_hw = net([probe])
        del net.yolo                                    # the frozen copy only served training
        self.dense = Dense(net, self.head).cuda().eval()
        self.n = n_views
        self.post = Post(self.head, self.k, float(self.pad_top), tuple(int(v) for v in self.inp_hw), (self.vw, self.vw))
        self.trt = TRTDense(engine) if engine else None
        self.graph, self.use_graph = None, graph
        torch.cuda.empty_cache()

    def preprocess(self, imgs):
        """BGR uint8 views -> padded RGB float batch on the GPU."""
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).cuda(non_blocking=True)
        x = x.flip(-1).permute(0, 3, 1, 2).float() / 255
        Hin, Win = self.inp_hw
        pt = int(self.pad_top)
        return F.pad(x, (0, int(Win) - x.shape[3], pt, int(Hin) - x.shape[2] - pt), value=114 / 255)

    @torch.no_grad()
    def run_dense(self, x):
        return self.trt(x) if self.trt is not None else self.dense(x)

    @torch.no_grad()
    def __call__(self, imgs, M):
        x = self.preprocess(imgs)
        d = self.run_dense(x)
        M = torch.as_tensor(np.asarray(M), dtype=torch.float32, device="cuda")
        if not self.use_graph:
            return self.post(d[0], d[1], M, d[2:2 + self.L], d[2 + self.L:])
        if self.graph is None:
            try:
                self._capture(d, M)
            except torch.OutOfMemoryError:              # small GPU: the graph's static copies do not fit
                print("[detector] not enough GPU memory for the CUDA graph: decoder runs eagerly (slower)", flush=True)
                self.use_graph, self.graph, self.static_in = False, None, None
                torch.cuda.empty_cache()
                return self.post(d[0], d[1], M, d[2:2 + self.L], d[2 + self.L:])
        for s, v in zip(self.static_in, (*d, M)):
            s.copy_(v)
        self.graph.replay()
        return self.static_out

    def _capture(self, d, M):
        self.static_in = [t.clone() for t in (*d, M)]
        si = self.static_in
        call = lambda: self.post(si[0], si[1], si[-1], si[2:2 + self.L], si[2 + self.L:-1])  # noqa: E731
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                call()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = call()


class CameraViews:
    """One fisheye camera's detection views: cuts them out of a frame, and turns the network's outputs for them into
    detections in fisheye pixels. view_names: which of the 7 views to run (default all; a site can skip views that
    see no road, see site.json "views")."""

    def __init__(self, cam, width=640, view_names=None, min_score=0.35, min_valid=0.5):
        self.vcs = [ViewCamera(cam, v) for v in layout(width=width) if view_names is None or v.name in view_names]
        assert self.vcs, f"no views selected from {view_names}"
        self.M = np.stack([vc.M for vc in self.vcs]).astype(np.float32)
        self.min_score, self.min_valid = min_score, min_valid

    def __len__(self):
        return len(self.vcs)

    def views(self, frame):
        return [vc.render(frame) for vc in self.vcs]

    def decode(self, out, b0=0):
        """out: the network's outputs as numpy (centre, aux, valid logit, cov_L, score, family, pad, boxes); this
        camera's views are rows b0 .. b0 + len(self) - 1."""
        c, aux, v, L, sc, fam, pad, bx = out
        dets = []
        for j, vc in enumerate(self.vcs):
            b = b0 + j
            W, H = vc.view.width, vc.view.height
            x0, y0, x1, y1 = bx[b].T
            keep = (~pad[b]) & (1 / (1 + np.exp(-v[b])) >= self.min_valid) & (sc[b] >= self.min_score)
            # a box touching the view's left, right or bottom edge is cut by it: another view holds the road user
            # whole. (The top edge is not tested: in the ring views it lies 10 deg above the horizon, beyond the road.)
            keep &= (x0 > EDGE_PX) & (x1 < W - 1 - EDGE_PX) & (y1 < H - 1 - EDGE_PX)
            idx = np.flatnonzero(keep)
            if not len(idx):
                continue
            pts = np.concatenate([c[b, idx][:, None], aux[b, idx].reshape(len(idx), -1, 2)], 1)     # (n, 5, 2)
            fpx = vc.view_to_fisheye(pts.reshape(-1, 2)).reshape(len(idx), -1, 2)
            Lb = L[b, idx]
            cov = np.einsum("nij,nkj->nik", np.tril(Lb), np.tril(Lb))
            val = 1 / (1 + np.exp(-v[b, idx]))
            for k, i in enumerate(idx):
                f = FAMILY[int(fam[b, i])]
                dets.append(dict(family=f, score=round(float(sc[b, i]), 3), valid=round(float(val[k]), 3),
                                 view=vc.view.name, fisheye_px=np.round(fpx[k, 0], 1).tolist(),
                                 corners=np.round(fpx[k, 1:2] if f == "pedestrian" else fpx[k, 1:5], 1).tolist(),
                                 cov_g=cov[k].round(6).tolist(), box_view=np.round(bx[b, i], 1).tolist()))
        return dets


def to_numpy(outs):
    return [t.float().cpu().numpy() if t.is_floating_point() else t.cpu().numpy() for t in outs]


class CameraDetector(CameraViews):
    """One camera alone through the network (the network's batch = this camera's views)."""

    def __init__(self, net: FootprintNet, cam, min_score=0.35, min_valid=0.5, view_names=None):
        super().__init__(cam, net.vw, view_names, min_score, min_valid)
        assert len(self) == net.n
        self.net = net

    def __call__(self, views):
        return self.decode(to_numpy(self.net(views, self.M)))
