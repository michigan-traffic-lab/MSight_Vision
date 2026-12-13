"""Frozen YOLO26x + a deformable-attention keypoint decoder that turns its boxes into ground contact points.

YOLO is untouched: weights frozen, eval mode (BatchNorm statistics fixed), run through its own predict() so the
detections are exactly the field pipeline's. A forward hook on the Detect head grabs its three input feature maps
(P3/P4/P5, strides 8/16/32). Everything trainable reads those features through its own projections, so it cannot
change a detection.

Decoder (Deformable DETR style, Zhu et al. 2021): one query per YOLO detection, initialised from the features at
an anchor point inside the box, a family embedding and geometry (box shape, how far from the nadir the box bottom
looks, through M). Each of 3 layers: self-attention among the queries of a view, multi-scale deformable
cross-attention around the current centre estimate (offsets scaled by the box), FFN; then heads refine
  centre      ground contact point in view pixels (vehicle footprint centre / pedestrian feet)
  aux         4 footprint corners (vehicles, two-wheelers) or the head (pedestrians, first point)
  cov         2x2 Cholesky factor of the centre's covariance on the normalized ground (camera height = 1)
  valid       logit: a real, labelled road user
Optional side adapters (low-rank residual convs, zero-initialised) refine the features for the decoder only.
quad_centre: the vehicle contact point is the centre of the predicted footprint plus a small residual (so the point
and the quad cannot disagree), and the pedestrian contact point stays within PED_RES box sizes of the box bottom
centre (which is already a good feet estimate).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

COCO_FAMILY = {"person": 2, "bicycle": 1, "motorcycle": 1, "car": 0, "bus": 0, "truck": 0}
COCO_KEEP = [0, 1, 2, 3, 5, 7]
ANCHOR_UP = torch.tensor([0.30, 0.15, 0.0])       # anchor = box bottom centre raised by this fraction of the height
CONF, IMGSZ = 0.25, 960
REFINE_MAX = 0.1          # refine: max corner / centre move (box sizes)
R5_MAX = 0.3              # refine5: max corner / centre move (box sizes)
P2_LAYER = 2              # p2: the YOLO26 layer whose output is the stride-4 feature map (C3k2 after two stride-2 convs)
CD_DIAG = bool(__import__("os").environ.get("CD_DIAG"))   # CornerDet: also keep alternative corner read-outs
CA_STEPS = int(__import__("os").environ.get("CA_STEPS", 3))   # corner anchor: at most this many gated read-outs
CA_STOP = float(__import__("os").environ.get("CA_STOP", 0.1))   # corner anchor: stop once every step size is below this
CA_STD_MAX = float(__import__("os").environ.get("CA_STD_MAX", "inf"))   # corner anchor: no move where std > this (px)
CA_CENTRE = __import__("os").environ.get("CA_CENTRE", "shift")   # corner anchor centre: shift | diag | ivar
CE_ALPHA = (lambda v: float(v) if v else None)(__import__("os").environ.get("CE_ALPHA"))   # centre anchor: fixed step (diagnostic)
CENTRE_BOX = __import__("os").environ.get("CENTRE_BOX", "off")   # vehicle centre from the anchor head's box: off | box | avg
CA_K = float(__import__("os").environ.get("CA_K", 0))   # corner anchor: apply a move only where |move| >= CA_K x its std
LAST_INPUT = None         # TunableYOLO's last letterboxed input (B, 3, H, W): the corner detector's image stem reads it
PED_RES = 0.15            # quad_centre: max pedestrian contact-point shift from the box bottom centre (box sizes)


class FrozenYOLO:
    def __init__(self, weights, device="cuda", imgsz=IMGSZ):
        from ultralytics import YOLO
        self.imgsz = imgsz
        self.yolo = YOLO(weights)
        self.yolo.model.to(device).eval()
        for p in self.yolo.model.parameters():
            p.requires_grad_(False)
        self.names = self.yolo.names
        self._feat, self._inp = None, None
        net = self.yolo.model.model
        net[-1].register_forward_hook(lambda m, i, o: setattr(self, "_feat", list(i[0])))
        net[0].register_forward_hook(lambda m, i, o: setattr(self, "_inp", i[0].shape))
        self.device = device

    def __call__(self, imgs):
        """BGR images (same size) -> (dets per image [(xyxy (n,4), family (n,), score (n,))], features, pad_top)."""
        res = self.yolo.predict(imgs, imgsz=self.imgsz, conf=CONF, classes=COCO_KEEP, verbose=False, device=self.device)
        feats = [f.clone() for f in self._feat]                       # out of inference mode -> usable by autograd
        H = imgs[0].shape[0]
        pad_top = (self._inp[2] - H) / 2
        assert self._inp[3] == imgs[0].shape[1], "views must be IMGSZ wide (no letterbox scaling)"
        dets, self.last_names = [], []
        for r in res:
            b = r.boxes
            self.last_names.append([self.names[int(c)] for c in b.cls.cpu().numpy()])
            fam = np.array([COCO_FAMILY[self.names[int(c)]] for c in b.cls.cpu().numpy()], np.int64)
            dets.append((b.xyxy.cpu().numpy().astype(np.float32), fam, b.conf.cpu().numpy().astype(np.float32)))
        return dets, feats, pad_top, self._inp[2:]

    def feature_channels(self):
        """Channels of the three feature maps the Detect head reads (differ between YOLO sizes)."""
        self([np.zeros((self.imgsz * 3 // 4, self.imgsz, 3), np.uint8)])
        return [int(f.shape[1]) for f in self._feat]

    def weights_digest(self):
        import hashlib
        h = hashlib.sha256()
        for k, v in sorted(self.yolo.model.state_dict().items()):
            h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()


class TunableYOLO(FrozenYOLO):
    """YOLO whose neck (layers neck_from .. Detect) is trained with the head, for heat-only heads: there YOLO's own
    boxes are not queries, so its features may move. A frozen copy (the parent) still gives the detections that
    supervise the heatmap's box codes, and the letterbox geometry; the features come from the tuned copy, run here
    with gradients. BatchNorm statistics stay frozen (eval mode); conv weights in the neck train."""

    def __init__(self, weights, device="cuda", imgsz=IMGSZ, neck_from=11, state=None, p2=False):
        super().__init__(weights, device, imgsz)
        from ultralytics import YOLO
        self.tune = YOLO(weights).model.to(device).eval()
        n = len(self.tune.model)
        for i, layer in enumerate(self.tune.model):
            for p in layer.parameters():
                p.requires_grad_(neck_from <= i < n - 1)
        if state is not None:
            self.tune.load_state_dict(state, strict=False)
        self._tfeat, self._p2 = None, None
        self.tune.model[-1].register_forward_hook(lambda m, i, o: setattr(self, "_tfeat", list(i[0])))
        self.p2 = p2
        if p2:                                      # small objects: the stride-4 map of layer 2 as a 4th, finest level
            self.tune.model[P2_LAYER].register_forward_hook(lambda m, i, o: setattr(self, "_p2", o))

    def parameters(self):
        return [p for p in self.tune.parameters() if p.requires_grad]

    def tuned_state(self):
        """The trained neck weights (to store with the head)."""
        return {k: v.detach().cpu() for k, v in self.tune.named_parameters() if v.requires_grad}

    def __call__(self, imgs):
        dets, _, pad_top, inp_hw = super().__call__(imgs)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs)[..., ::-1])).to(self.device).permute(0, 3, 1, 2).float() / 255
        pt = int(pad_top)
        x = F.pad(x, (0, 0, pt, int(inp_hw[0]) - x.shape[2] - pt), value=114 / 255)      # predict()'s letterbox
        global LAST_INPUT
        LAST_INPUT = x
        self.tune(x)
        return dets, ([self._p2] if self.p2 else []) + self._tfeat, pad_top, inp_hw

    def feature_channels(self):
        _, feats, _, _ = self([np.zeros((self.imgsz * 3 // 4, self.imgsz, 3), np.uint8)])
        return [int(f.shape[1]) for f in feats]


class RfDetrPyramid(nn.Module):
    """RF-DETR's encoder (windowed DINOv2, COCO-detection-pretrained in RF-DETR) and a simple pyramid on its 4 exported
    blocks, all at stride 16: shallow to deep -> P2 / P3 / P4 / P5 (as DPT: the shallower block for the finer level),
    2 and 1 transposed convs up, identity, a stride-2 conv down."""
    OUT = (128, 256, 384, 384)

    def __init__(self, enc, c=384):
        super().__init__()
        self.enc = enc
        up = lambda ci, co: nn.Sequential(nn.ConvTranspose2d(ci, co, 2, 2), nn.GroupNorm(32, co), nn.GELU())  # noqa: E731
        self.p2 = nn.Sequential(up(c, 256), up(256, self.OUT[0]))
        self.p3 = up(c, self.OUT[1])
        self.p5 = nn.Sequential(nn.Conv2d(c, self.OUT[3], 3, 2, 1), nn.GroupNorm(32, self.OUT[3]), nn.GELU())

    def forward(self, x):
        f = self.enc(x)
        return [self.p2(f[0]), self.p3(f[1]), f[2], self.p5(f[3])]


class RfDetrBackbone:
    """RF-DETR-M's backbone in place of YOLO (--backbone rfdetr_m): RfDetrPyramid, from RF-DETR-M's COCO checkpoint,
    trained with the head; views at a multiple of 32 (patch 16, 2 windows). Same interface as TimmBackbone (p2 only)."""
    CKPT = "rf-detr-medium.pth"        # RF-DETR-M's COCO checkpoint (rfdetr finds or downloads it); env RFDETR_CKPT overrides

    def __init__(self, name, device="cuda", teacher=None, teacher_imgsz=640, state=None, p2=True, ckpt=None):
        import os
        from rfdetr import RFDETRMedium
        assert p2, "rfdetr_m: P2-P5 only"
        enc = RFDETRMedium(pretrain_weights=ckpt or os.environ.get("RFDETR_CKPT", self.CKPT),
                           resolution=teacher_imgsz).model.model.backbone[0].encoder
        self.net = RfDetrPyramid(enc)
        if state is not None:
            self.net.load_state_dict({k: v.float() for k, v in state.items()})
        self.net.to(device).eval()
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        self.teacher = FrozenYOLO(teacher, device, imgsz=teacher_imgsz) if teacher else None
        self.device, self.name = device, name
        self.last_names = []

    __call__ = lambda self, imgs: TimmBackbone.__call__(self, imgs)                     # noqa: E731
    parameters = lambda self: list(self.net.parameters())                                # noqa: E731
    tuned_state = lambda self: TimmBackbone.tuned_state(self)                            # noqa: E731
    weights_digest = lambda self: TimmBackbone.weights_digest(self)                      # noqa: E731

    def feature_channels(self):
        return list(RfDetrPyramid.OUT)


def make_backbone(name, *a, **k):
    """--backbone: rfdetr_m -> RfDetrBackbone, anything else a timm model."""
    return (RfDetrBackbone if name.startswith("rfdetr") else TimmBackbone)(name, *a, **k)


class TimmBackbone:
    """A non-YOLO backbone (timm, ImageNet-pretrained, trained with the head) giving stride 8 / 16 / 32 features (and 4 first with p2), for
    heat-only heads: the heatmap gives every query, so no detector runs at inference. In training a frozen YOLO
    teacher (FrozenYOLO) still boxes the frame, only to supervise the heatmap's box codes (and the box-matching of
    build_batch); teacher=None at inference. Same call signature as FrozenYOLO: imgs (BGR, same size, sides multiples
    of 32) -> (dets, features, pad_top = 0, input (H, W)). BatchNorm statistics stay as pretrained (eval mode)."""

    def __init__(self, name, device="cuda", teacher=None, teacher_imgsz=1280, state=None, pretrained=True, p2=False):
        import timm
        net = timm.create_model(name, pretrained=pretrained and state is None, features_only=True)
        red = net.feature_info.reduction()
        idx = [red.index(r) for r in ((4, 8, 16, 32) if p2 else (8, 16, 32))]      # p2: the stride-4 stage first
        self.net = timm.create_model(name, pretrained=pretrained and state is None, features_only=True, out_indices=idx)
        if state is not None:
            self.net.load_state_dict({k: v.float() for k, v in state.items()})
        self.net.to(device).eval()
        cfg = self.net.pretrained_cfg
        self.mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=device).view(1, 3, 1, 1)
        self.teacher = FrozenYOLO(teacher, device, imgsz=teacher_imgsz) if teacher else None
        self.device, self.name = device, name
        self.last_names = []

    def __call__(self, imgs):
        if self.teacher is not None:
            dets = self.teacher(imgs)[0]
            self.last_names = self.teacher.last_names
        else:
            dets = [(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32)) for _ in imgs]
            self.last_names = [[] for _ in imgs]
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs)[..., ::-1])).to(self.device).permute(0, 3, 1, 2).float() / 255
        feats = self.net((x - self.mean) / self.std)
        return dets, list(feats), 0.0, (x.shape[2], x.shape[3])

    def feature_channels(self):
        return list(self.net.feature_info.channels())

    def parameters(self):
        return list(self.net.parameters())

    def tuned_state(self):
        return {k: v.detach().cpu().half() for k, v in self.net.state_dict().items()}

    def weights_digest(self):
        return self.teacher.weights_digest() if self.teacher is not None else "no-teacher"


def load_backbone(ck, device="cuda", imgsz=None, root=None, teacher=False):
    """The image network a checkpoint was trained with: a timm backbone, a tuned YOLO, or the frozen YOLO."""
    from pathlib import Path
    a = ck["args"]
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    imgsz = imgsz or a.get("view_width", 960)
    if a.get("backbone"):
        t = str(root / ".weights" / Path(a["teacher"]).name) if teacher and a.get("teacher") else None
        if a["backbone"].startswith("rfdetr"):
            return RfDetrBackbone(a["backbone"], device, teacher=t, teacher_imgsz=imgsz, state=ck["backbone_state"],
                                  p2=a.get("p2", False))
        return TimmBackbone(a["backbone"], device, teacher=t, teacher_imgsz=imgsz, state=ck["backbone_state"], pretrained=False,
                            p2=a.get("p2", False))
    wpath = str(root / ".weights" / Path(a.get("weights", "yolo26x.pt")).name)
    if "yolo_tuned" in ck:
        return TunableYOLO(wpath, device, imgsz=imgsz, neck_from=a["tune_neck"], state={k: v.float() for k, v in ck["yolo_tuned"].items()},
                           p2=a.get("p2", False))
    return FrozenYOLO(wpath, device, imgsz=imgsz)


class SideAdapter(nn.Module):
    def __init__(self, c, r=64):
        super().__init__()
        self.down = nn.Conv2d(c, r, 1)
        self.dw = nn.Conv2d(r, r, 3, padding=1, groups=r)
        self.up = nn.Conv2d(r, c, 1)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.gelu(self.dw(self.down(x))))


_CONST = {}


def const(vals, device):
    """A small constant tensor on a device, made once (a CUDA graph cannot capture the host-to-device copy)."""
    key = (tuple(vals), str(device))
    if key not in _CONST:
        _CONST[key] = torch.tensor(vals, dtype=torch.float32, device=device)
    return _CONST[key]


class MSDeformAttn(nn.Module):
    def __init__(self, d=256, levels=3, heads=8, points=4):
        super().__init__()
        self.d, self.L, self.Hh, self.P = d, levels, heads, points
        self.off = nn.Linear(d, heads * levels * points * 2)
        self.att = nn.Linear(d, heads * levels * points)
        self.val = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.off.weight)
        th = torch.arange(heads, dtype=torch.float32) * (2 * math.pi / heads)
        grid = torch.stack([th.cos(), th.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(heads, 1, 1, 2).repeat(1, levels, points, 1)
        grid *= torch.arange(1, points + 1, dtype=torch.float32).view(1, 1, -1, 1)
        with torch.no_grad():
            self.off.bias.copy_(grid.view(-1))
        nn.init.zeros_(self.att.weight); nn.init.zeros_(self.att.bias)

    def forward(self, q, ref, scale, values):
        """q (B,N,d); ref, scale (B,N,2) in [0,1] image coordinates; values: per level (B,d,H,W).
        offset_mode "box" (default): the sampling offsets are fractions of the query's box (scale);
        "level": they are in the level's own cells (Deformable DETR), whatever the box: the box only reaches the
        offsets through the query's embedding, so a wrong box (large or near vehicles) does not stretch the pattern."""
        B, N, _ = q.shape
        Hh, L, P, dh = self.Hh, self.L, self.P, self.d // self.Hh
        off = self.off(q).view(B, N, Hh, L, P, 2)
        att = self.att(q).view(B, N, Hh, L * P).softmax(-1).view(B, N, Hh, L, P)
        level_mode = getattr(self, "offset_mode", "box") == "level"
        if not level_mode:
            loc = ref[:, :, None, None, None, :] + off / P * scale[:, :, None, None, None, :] * 0.5
        out = 0
        pre = getattr(self, "pre", None)         # fast inference (fast_infer.py): the value maps projected beforehand
        for l, v in enumerate(values):
            Hl, Wl = v.shape[-2:]
            # this level's sampling positions (B, N, Hh, P, 2) in [0, 1]
            loc_l = (ref[:, :, None, None, :] + off[:, :, :, l] / const((float(Wl), float(Hl)), q.device)) if level_mode \
                else loc[:, :, :, l]
            if pre is not None:
                v = pre[l].reshape(B * Hh, dh, Hl, Wl)
            else:
                v = self.val(v.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B * Hh, dh, Hl, Wl)
            grid = loc_l.permute(0, 2, 1, 3, 4).reshape(B * Hh, N, P, 2) * 2 - 1
            s = F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=False)   # (B*Hh, dh, N, P)
            w = att[:, :, :, l].permute(0, 2, 1, 3).reshape(B * Hh, 1, N, P)
            out = out + (s * w).sum(-1)
        out = out.view(B, Hh, dh, N).permute(0, 3, 1, 2).reshape(B, N, self.d)
        return self.out(out)

    def project(self, values):
        """The value maps of this layer, (B, d, H, W) per level: the query-independent part of forward."""
        return [F.conv2d(v, self.val.weight[:, :, None, None], self.val.bias) for v in values]


def sine_embed(xy, d=256, temp=10000):
    """(…, 2) in [0,1] -> (…, d)."""
    n = d // 4
    dim = temp ** (torch.arange(n, device=xy.device, dtype=torch.float32) / n)
    p = xy[..., None] * 2 * math.pi / dim
    return torch.cat([p[..., 0, :].sin(), p[..., 0, :].cos(), p[..., 1, :].sin(), p[..., 1, :].cos()], -1)


class DecoderLayer(nn.Module):
    def __init__(self, d=256, heads=8, ff=1024, levels=3, points=4):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = MSDeformAttn(d, levels, heads, points)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, pos, ref, scale, values, pad_mask):
        if getattr(self, "obj_sa", True):      # self-attention among the objects of a view (off: --no-obj-sa ablation)
            x = q + pos
            q = self.n1(q + self.sa(x, x, q, key_padding_mask=pad_mask, need_weights=False)[0])
        q = self.n2(q + self.ca(q + pos, ref, scale, values))
        return self.n3(q + self.ff(q))


def mlp(i, h, o, n=2):
    layers = []
    for k in range(n):
        layers += [nn.Linear(i if k == 0 else h, h if k < n - 1 else o)] + ([nn.ReLU()] if k < n - 1 else [])
    return nn.Sequential(*layers)


class FootprintHead(nn.Module):
    N_GEO = 11

    def __init__(self, in_ch=(384, 768, 768), d=256, layers=3, adapters=False, quad_centre=False):
        super().__init__()
        self.quad_centre = quad_centre
        self.adapters = nn.ModuleList([SideAdapter(c) for c in in_ch]) if adapters else None
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, d, 1), nn.GroupNorm(32, d)) for c in in_ch])
        self.fam = nn.Embedding(3, d)
        self.geo = mlp(self.N_GEO, d, d)
        self.pos = mlp(d, d, d)
        self.layers = nn.ModuleList([DecoderLayer(d, levels=len(in_ch)) for _ in range(layers)])
        self.h_centre = nn.ModuleList([mlp(d, d, 2, 3) for _ in range(layers)])
        self.h_aux = nn.ModuleList([mlp(d, d, 8, 3) for _ in range(layers)])
        self.h_cov = nn.ModuleList([mlp(d, d, 3, 2) for _ in range(layers)])
        self.h_valid = nn.ModuleList([nn.Linear(d, 1) for _ in range(layers)])
        for h in self.h_centre:
            nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
        for h in self.h_cov:
            nn.init.zeros_(h[-1].weight)
            with torch.no_grad():
                h[-1].bias.copy_(torch.tensor([math.log(0.05), 0.0, math.log(0.05)]))
        self.aux_init = nn.Parameter(torch.tensor([[1, 0.3], [-1, 0.3], [-1, -0.3], [1, -0.3]], dtype=torch.float32).flatten() * 0.6)

    @staticmethod
    def geometry(boxes, M, score, img_wh):
        """Per-query geometry features (B, N, N_GEO)."""
        from .geometry import ground_of_view_px, ray_of_px
        W, H = img_wh
        x0, y0, x1, y1 = boxes.unbind(-1)
        w, h = (x1 - x0).clamp_min(1), (y1 - y0).clamp_min(1)
        cx = (x0 + x1) / 2
        g_bot = ground_of_view_px(M, torch.stack([cx, y1], -1)).norm(dim=-1).clamp(0, 10)
        ray_top = ray_of_px(M, torch.stack([cx, y0], -1))
        return torch.stack([cx / W, (y0 + y1) / 2 / H, w / W, h / H, (w / h).log(), g_bot / 5, (g_bot + 1e-3).log(),
                            ray_top[..., 2], score, x0 / W, y1 / H], -1)

    def forward(self, feats, pad_top, inp_hw, boxes, family, score, M, img_wh, pad_mask):
        """boxes (B,N,4) view px; family, score (B,N); M (B,3,3); pad_mask (B,N) True = padding.
        Returns per layer dict(centre (B,N,2) view px, aux (B,N,4,2) px, cov_L (B,N,2,2), valid (B,N))."""
        if self.adapters is not None:
            feats = [a(f) for a, f in zip(self.adapters, feats)]
        values = [p(f) for p, f in zip(self.proj, feats)]
        Hin, Win = inp_hw
        to_norm = lambda uv: torch.stack([uv[..., 0] / Win, (uv[..., 1] + pad_top) / Hin], -1)
        x0, y0, x1, y1 = boxes.unbind(-1)
        wh = torch.stack([(x1 - x0).clamp_min(2), (y1 - y0).clamp_min(2)], -1)
        up = const(ANCHOR_UP.tolist(), boxes.device)[family]
        centre = torch.stack([(x0 + x1) / 2, y1 - up * wh[..., 1]], -1)
        bottom = torch.stack([(x0 + x1) / 2, y1], -1)
        scale = wh / const((float(Win), float(Hin)), boxes.device)
        q = sum(F.grid_sample(v, to_norm(centre)[:, :, None, :] * 2 - 1, align_corners=False)[..., 0].transpose(1, 2)
                for v in values)
        q = q + self.fam(family) + self.geo(self.geometry(boxes, M, score, img_wh))
        outs = []
        for k, layer in enumerate(self.layers):
            ref = to_norm(centre)
            pos = self.pos(sine_embed(ref))
            q = layer(q, pos, ref, scale, values, pad_mask)
            if self.quad_centre:
                prev = centre.detach()
                aux = prev[..., None, :] + (self.h_aux[k](q) + self.aux_init).view(*q.shape[:2], 4, 2) * wh[..., None, :] * 0.5
                r = self.h_centre[k](q)
                veh_c = aux.mean(-2) + r * wh * 0.25
                ped_c = bottom + torch.tanh(r) * wh * PED_RES
                centre = torch.where((family == 2)[..., None], ped_c, veh_c)
            else:
                centre = centre.detach() + self.h_centre[k](q) * wh * 0.5
                aux = centre[..., None, :] + (self.h_aux[k](q) + self.aux_init).view(*q.shape[:2], 4, 2) * wh[..., None, :] * 0.5
            c = self.h_cov[k](q)
            Lc = torch.zeros(*q.shape[:2], 2, 2, device=q.device)
            Lc[..., 0, 0] = c[..., 0].clamp(-8, 3).exp()
            Lc[..., 1, 0] = c[..., 1]
            Lc[..., 1, 1] = c[..., 2].clamp(-8, 3).exp()
            outs.append(dict(centre=centre, aux=aux, cov_L=Lc, valid=self.h_valid[k](q)[..., 0]))
        return outs


def csqrt(x, eps=1e-8):
    """Principal square root of a complex tensor with a finite gradient near 0."""
    r = x.abs().clamp_min(eps)
    return torch.polar(r.sqrt(), x.angle() / 2)


def parallelogram_from_points(z, c, s):
    """Order-free projection of 4 points onto the parallelogram family, by symmetric functions.

    z (..., 4, 2) points, c (..., 2) centre, s (...) scale. The parallelogram with corners c +- u, c +- v (u, v the
    half-diagonals, complex numbers) is the root set of (w^2 - u^2)(w^2 - v^2) = w^4 - S w^2 + P. S and P follow from
    power sums of the points relative to c (Newton): S = 1/2 sum w^2, P = 1/2 (S^2 - 1/2 sum w^4). Both are symmetric
    in the points, so which slot holds which corner does not matter. Returns corners (..., 4, 2) in cyclic order.
    """
    w = torch.view_as_complex(((z - c[..., None, :]) / s[..., None, None]).contiguous())
    S = 0.5 * (w ** 2).sum(-1)
    P = 0.5 * (S ** 2 - 0.5 * (w ** 4).sum(-1))
    disc = csqrt(S * S - 4 * P)
    u, v = csqrt((S + disc) / 2), csqrt((S - disc) / 2)
    corners = torch.stack([u, v, -u, -v], -1)                         # cyclic: u and v are half-diagonals
    return c[..., None, :] + torch.view_as_real(corners) * s[..., None, None]


class CornerLayer(nn.Module):
    """Corner sub-queries: self-attention within each object's 4, deformable attention around each one's point."""

    def __init__(self, d=256, heads=8, ff=1024, levels=3, points=4):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = MSDeformAttn(d, levels, heads, points)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, pos, ref, scale, values):
        """q, pos (B, N, 4, d); ref (B, N, 4, 2) normalized; scale (B, N, 2)."""
        B, N, K, d = q.shape
        x = (q + pos).reshape(B * N, K, d)
        q = self.n1(q + self.sa(x, x, q.reshape(B * N, K, d), need_weights=False)[0].view(B, N, K, d))
        sc = scale[:, :, None, :].expand(B, N, K, 2).reshape(B, N * K, 2)
        q = self.n2(q + self.ca((q + pos).reshape(B, N * K, d), ref.reshape(B, N * K, 2), sc, values).view(B, N, K, d))
        return self.n3(q + self.ff(q))


class FootprintHeadV2(FootprintHead):
    """Two alternative ways to output the 4 footprint corners without an order (compared against each other).

    corner_mode="queries"  4 corner sub-queries per object (instance query + a shared corner embedding + the position
        of their own point): self-attention within each object's 4, deformable attention around each one's point,
        each moves its point. The 4 points are the corners as they come (a set: trained with the best of the 24
        assignments to the labelled corners); the vehicle contact point is their mean plus a small residual.
    corner_mode="poly"  no sub-queries: the instance query regresses the contact point c and the coefficients S, P
        (complex, in box units) of w^4 - S w^2 + P, whose 4 roots c +- u, c +- v are the corners of a parallelogram
        centred on c. S, P do not change when corners are relabelled, so there is no order to learn; trained on the
        decoded corners (best of the 8 cyclic orders).
    corner_mode="hybrid"  the corner sub-queries of "queries" find the corners by attention; their 4 points are
        turned into a parallelogram by symmetric functions (parallelogram_from_points: power sums -> S, P -> the
        closed-form roots), so the output is the order-free parallelogram of "poly" while the evidence comes from
        attention at the corners. The raw points also get a set loss (best of 24) to keep them on the corners.
    corner_mode="coupled"  as "hybrid", but the 4 sub-queries' sampling positions are never free: at every layer they
        are the corners c +- u, c +- v of the current parallelogram (centre and polynomial roots), so where the 4 look
        is one shape, not 4 independent points. Each sub-query proposes a move of its corner; the moved points go back
        through the order-free projection (power sums -> S, P -> roots) to the next parallelogram. The sub-queries
        share weights (the roots have no fixed order, so a corner cannot own parameters without bringing the order back).
    heat_only (with candidates): the queries are the heatmap's peaks alone, YOLO boxes are not used as queries.
    refine: after the last layer, a refinement stage on the finest features (P3): 4 corner sub-queries (shared
        weights, so the roots' arbitrary order does not matter) each attend at their own corner of the parallelogram
        and move it by at most REFINE_MAX box sizes; the instance query moves the vehicle contact point likewise.
        The corners are not projected back to a parallelogram. Offsets start at zero (the stage starts as identity).
        Output appended as one more layer (supervised like the others, the final output).
    Pedestrians in all modes: contact point = box bottom centre + residual within PED_RES box sizes; head from the
    instance query (aux[:, :, 0]).
    """

    def __init__(self, in_ch=(384, 768, 768), d=256, layers=3, adapters=False, corner_mode="queries", candidates=False,
                 heat_only=False, refine=False, refine5=False, p2=False, anchor=False, anchor_refine=False,
                 corner_det=False, corner_anchor=False, ca_fuse=True, centre_anchor=False, ce_levels=4, obj_sa=True,
                 attn_offsets="box", hbb_head=False):
        super().__init__(in_ch, d, layers, adapters)
        # hbb_head (--hbb-mode decoder): a second output FFN on the last layer's instance query, beside the footprint
        # ones: the road user's 2D box (a refinement of the query's box: centre shift and log-size change in its units)
        # and a box score. Trained only on external box-labelled data (the footprint heads only on ours); everything
        # before the last FFNs is shared.
        self.h_hbb = None
        if hbb_head:
            self.h_hbb = mlp(d, d, 5, 3)
            nn.init.zeros_(self.h_hbb[-1].weight)
            with torch.no_grad():
                self.h_hbb[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0, -2.0]))
        # obj_sa=False (ablation): the instance queries do not attend to each other; each object only looks around
        # itself (deformable attention); the 4 corner sub-queries of one object still attend to each other
        for layer in self.layers:
            layer.obj_sa = obj_sa
        # corner_anchor: the anchor map without boxes: a Detect-style head on P2-P5 whose every cell says "a corner here
        # would move by (dx, dy)"; fused into the heat branch like the anchor head, and read at the decoder's corners
        # with the box anchor head kept (staged training), the corner branch only refines: it is not fused (ca_fuse)
        assert not corner_anchor or p2, "--corner-anchor needs --p2"
        assert not (corner_anchor and anchor and ca_fuse), "--corner-anchor beside --anchor-head: --ca-no-fuse"
        self.ca_fuse = ca_fuse
        self.canchor = CornerAnchorHead(in_ch[-4:], d=d) if corner_anchor else None
        self.canchor_preds = None
        if corner_anchor:
            # the gate: per corner and step, the step size (model.CornerGate); starts at 0.88
            self.ca_gate = CornerGate(levels=len(CornerAnchorHead.STRIDES))
        # centre_anchor: the same field and gate for the vehicle centre (contact point): every cell of P2-P5 says where
        # a vehicle centre near it really is; read at the decoder's centre, gated, iterated (refinement only, not fused)
        assert not centre_anchor or p2, "--centre-anchor needs --p2"
        # ce_levels 3: the field on P3-P5 only (as YOLO's box head: the centre lies under the car, so it takes the
        # receptive field of the whole vehicle; P2 sees only local texture)
        self.ce_levels = ce_levels
        self.cenchor = CornerAnchorHead(in_ch[-ce_levels:], d=d, strides=CornerAnchorHead.STRIDES[-ce_levels:])             if centre_anchor else None
        self.cenchor_preds = None
        if centre_anchor:
            self.ce_gate = CornerGate(levels=ce_levels, n_point=6 + ce_levels)
        # corner_det: YOLO's dense anchor-point regression applied to the footprint corners, on stride-4 / stride-2 detail
        assert not corner_det or p2, "--corner-det needs --p2 (the stride-4 neck map)"
        self.cd = CornerDet(in_ch[0], d) if corner_det else None
        self.cd_maps = None
        self.p2 = p2
        # anchor: YOLO's box head on P3-P5 (the last 3 levels), trained alongside and fused into the heat branch
        self.anchor = AnchorHead(in_ch[-3:], d=d) if anchor else None
        self.anchor_preds = None
        # anchor_refine: YOLO-style per-corner offset regression from the anchor head's features, after the decoder
        assert not anchor_refine or anchor, "--anchor-refine needs --anchor-head"
        self.ar = AnchorCornerRefine(self.anchor.det.cv2[0][-1].in_channels, 3, d) if anchor_refine else None
        self.anchor_hid = None
        if p2:
            # the stride-4 map is shallow (two convs + one C3k2 deep): FPN-style, the upsampled P3 values bring the
            # semantics, a 3x3 conv merges them with the fine detail
            self.p2_fuse = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(32, d))
        self.corner_mode = corner_mode
        self.heat_only = heat_only
        self.refine = refine
        self.refine5 = refine5
        if refine5:
            # the 4 corners and the centre as 5 tokens: their features where they sit, the instance query, a role
            # embedding, position; self-attention among the 5, then a free offset each (the footprint on the raw
            # fisheye is not a parallelogram; the parallelogram stage gives the start)
            self.r5_role = nn.Parameter(torch.zeros(5, d))
            nn.init.normal_(self.r5_role, std=0.02)
            self.r5_enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 8, 1024, dropout=0.0, batch_first=True,
                                                                           norm_first=True), 2)
            self.h_r5 = mlp(d, d, 2, 3)
            nn.init.zeros_(self.h_r5[-1].weight); nn.init.zeros_(self.h_r5[-1].bias)
        if refine:
            self.ref_layer = CornerLayer(d, levels=1)
            self.ref_emb = nn.Parameter(torch.zeros(d))
            self.h_ref_pt, self.h_ref_c = mlp(d, d, 2, 3), mlp(d, d, 2, 3)
            for h in (self.h_ref_pt, self.h_ref_c):
                nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
        self.cand = CandidateHead(d, width=128 if p2 else d) if candidates else None
        self.attn_offsets = attn_offsets
        if corner_mode in ("queries", "hybrid", "coupled"):
            self.corner_layers = nn.ModuleList([CornerLayer(d, levels=len(in_ch)) for _ in range(layers)])
            self.corner_emb = nn.Parameter(torch.zeros(d))
            self.h_point = nn.ModuleList([mlp(d, d, 2, 3) for _ in range(layers)])
            for h in self.h_point:
                nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)
        else:
            # start from the prior footprint shape (aux_init) expressed as S, P
            z = torch.view_as_complex(self.aux_init.detach().view(4, 2).contiguous() * 0.5)
            S0 = 0.5 * (z ** 2).sum(); P0 = 0.5 * (S0 ** 2 - 0.5 * (z ** 4).sum())
            self.h_poly = nn.ModuleList([mlp(d, d, 4, 3) for _ in range(layers)])
            for h in self.h_poly:
                nn.init.zeros_(h[-1].weight)
                with torch.no_grad():
                    h[-1].bias.copy_(torch.tensor([S0.real, S0.imag, P0.real, P0.imag]))

        # attn_offsets "level": every deformable attention samples at offsets in its levels' own cells (the box only
        # informs the query), not as fractions of the query's box (--attn-offsets)
        for m in self.modules():
            if isinstance(m, MSDeformAttn):
                m.offset_mode = attn_offsets

    def features(self, feats):
        """Decoder features (B, d, H, W) per level: side adapters, then projections. With the anchor head: its
        predictions (kept in self.anchor_preds for the loss) fused into the finest level, which the heat branch reads."""
        raw = feats
        if self.adapters is not None:
            feats = [a(f) for a, f in zip(self.adapters, feats)]
        values = [p(f) for p, f in zip(self.proj, feats)]
        if getattr(self, "p2", False):
            v0, v1 = values[0], values[1]
            values[0] = self.p2_fuse(v0 + F.interpolate(v1, size=v0.shape[-2:], mode="nearest"))
        if getattr(self, "anchor", None) is not None:
            self.anchor_preds = self.anchor(raw[-3:])
            if getattr(self, "ar", None) is not None:                  # the box branch's features at P3-P5
                self.anchor_hid = [c[:-1](f) for c, f in zip(self.anchor.det.cv2, raw[-3:])]
            values[0] = values[0] + self.anchor.fuse(self.anchor.fusion_map(self.anchor_preds, values[0].shape[-2:]))
        if getattr(self, "cd", None) is not None:
            self.cd_maps = self.cd(LAST_INPUT, raw[0], values[0])
        if getattr(self, "cenchor", None) is not None:
            self.cenchor_preds = self.cenchor(raw[-self.ce_levels:])
        if getattr(self, "canchor", None) is not None:
            self.canchor_preds = self.canchor(raw[-4:])
            if getattr(self, "ca_fuse", True):
                values[0] = values[0] + self.canchor.fuse(self.canchor.fusion_map(self.canchor_preds, values[0].shape[-2:]))
        return values

    def forward(self, feats, pad_top, inp_hw, boxes, family, score, M, img_wh, pad_mask, values=None):
        if values is None:
            values = self.features(feats)
        Hin, Win = inp_hw
        to_norm = lambda uv: torch.stack([uv[..., 0] / Win, (uv[..., 1] + pad_top) / Hin], -1)
        x0, y0, x1, y1 = boxes.unbind(-1)
        wh = torch.stack([(x1 - x0).clamp_min(2), (y1 - y0).clamp_min(2)], -1)
        s = (wh[..., 0] * wh[..., 1]).sqrt()
        up = const(ANCHOR_UP.tolist(), boxes.device)[family]
        centre = torch.stack([(x0 + x1) / 2, y1 - up * wh[..., 1]], -1)
        bottom = torch.stack([(x0 + x1) / 2, y1], -1)
        scale = wh / const((float(Win), float(Hin)), boxes.device)
        q = sum(F.grid_sample(v, to_norm(centre)[:, :, None, :] * 2 - 1, align_corners=False)[..., 0].transpose(1, 2)
                for v in values)
        q = q + self.fam(family) + self.geo(self.geometry(boxes, M, score, img_wh))
        if self.corner_mode in ("queries", "hybrid", "coupled"):
            pts = centre[..., None, :] + self.aux_init.view(4, 2) * wh[..., None, :] * 0.5      # 4 distinct starts
        outs = []
        ped = (family == 2)[..., None]
        for k, layer in enumerate(self.layers):
            ref = to_norm(centre)
            q = layer(q, self.pos(sine_embed(ref)), ref, scale, values, pad_mask)
            r = self.h_centre[k](q)
            if self.corner_mode in ("queries", "hybrid", "coupled"):
                cq = q[:, :, None, :].expand(-1, -1, 4, -1) + self.corner_emb
                pref = to_norm(pts)
                cq = self.corner_layers[k](cq, self.pos(sine_embed(pref)), pref, scale, values)
                pts = pts.detach() + self.h_point[k](cq) * wh[..., None, :] * 0.5
                veh_c = pts.mean(-2) + r * wh * 0.25
                if self.corner_mode in ("hybrid", "coupled"):
                    quad = parallelogram_from_points(pts, pts.mean(-2), s)
                    quad = quad - quad.mean(-2, keepdim=True) + veh_c[..., None, :]
                    if self.corner_mode == "coupled":
                        pts = quad.detach()                    # next layer samples at the parallelogram's corners
                else:
                    quad = pts
            else:
                veh_c = centre.detach() + r * wh * 0.5
                sp = self.h_poly[k](q)
                S = torch.complex(sp[..., 0], sp[..., 1]); P = torch.complex(sp[..., 2], sp[..., 3])
                disc = csqrt(S * S - 4 * P)
                u, v = csqrt((S + disc) / 2), csqrt((S - disc) / 2)
                quad = veh_c[..., None, :] + torch.view_as_real(torch.stack([u, v, -u, -v], -1)) * s[..., None, None]
            ped_c = bottom + torch.tanh(r) * wh * PED_RES
            centre = torch.where(ped, ped_c, veh_c)
            head_pt = bottom + (self.h_aux[k](q)[..., :2] + const((0.0, -1.8), q.device)) * wh * 0.5
            aux = torch.where(ped[..., None], head_pt[..., None, :].expand_as(quad), quad)
            c = self.h_cov[k](q)
            Lc = torch.zeros(*q.shape[:2], 2, 2, device=q.device)
            Lc[..., 0, 0] = c[..., 0].clamp(-8, 3).exp()
            Lc[..., 1, 0] = c[..., 1]
            Lc[..., 1, 1] = c[..., 2].clamp(-8, 3).exp()
            o = dict(centre=centre, aux=aux, aux_is_set=self.corner_mode == "queries", cov_L=Lc,
                     valid=self.h_valid[k](q)[..., 0])
            if self.corner_mode in ("hybrid", "coupled"):
                o["points"] = pts
            outs.append(o)
            centre = centre.detach()
        if self.h_hbb is not None:
            hb = self.h_hbb(q)
            bc = torch.stack([(x0 + x1) / 2, (y0 + y1) / 2], -1) + hb[..., :2] * wh
            bwh = wh * hb[..., 2:4].clamp(-3, 3).exp()
            outs[-1]["hbb"] = torch.cat([bc - bwh / 2, bc + bwh / 2], -1)
            outs[-1]["hbb_logit"] = hb[..., 4]
        if self.refine:
            last = outs[-1]
            veh = ~ped
            quad0 = last["aux"]
            cq = q[:, :, None, :].expand(-1, -1, 4, -1) + self.ref_emb
            pref = to_norm(quad0.detach())
            cq = self.ref_layer(cq, self.pos(sine_embed(pref)), pref, scale, values[:1])
            quad1 = quad0 + torch.tanh(self.h_ref_pt(cq)) * wh[..., None, :] * REFINE_MAX
            c1 = last["centre"] + torch.tanh(self.h_ref_c(q)) * wh * REFINE_MAX
            outs.append(dict(last, centre=torch.where(veh, c1, last["centre"]),
                             aux=torch.where(veh[..., None], quad1, quad0)))
        if getattr(self, "ar", None) is not None:
            last = outs[-1]
            P0 = last["aux"].detach()
            noise = float(__import__("os").environ.get("AR_NOISE", 0))   # diagnostic: a known error for it to undo
            if noise:
                self.ar_noise = (torch.rand_like(P0) * 2 - 1) * noise
                P0 = P0 + self.ar_noise
            P1 = self.ar(self.anchor_hid, q, P0, to_norm)
            self.ar_off = (P1 - P0).detach()
            if noise and P1.requires_grad:             # diagnostic: the loss gradient on the refined corners
                P1.retain_grad()
                self.ar_P1 = P1
            veh = ~ped
            c1 = last["centre"] + (P1.mean(-2) - P0.mean(-2))         # the contact point follows the corners
            outs.append(dict(last, centre=torch.where(veh, c1, last["centre"]),
                             aux=torch.where(veh[..., None], P1, last["aux"])))
        if getattr(self, "cd", None) is not None:
            last = outs[-1]
            P0 = last["aux"].detach()
            noise = float(__import__("os").environ.get("AR_NOISE", 0))   # diagnostic: a known error for it to undo
            if noise:
                self.ar_noise = (torch.rand_like(P0) * 2 - 1) * noise
                P0 = P0 + self.ar_noise
            P1 = self.cd.refine(*self.cd_maps, P0, pad_top)
            self.ar_off = (P1 - P0).detach()
            veh = ~ped
            c1 = last["centre"] + (P1.mean(-2) - P0.mean(-2))         # the contact point follows the corners
            outs.append(dict(last, centre=torch.where(veh, c1, last["centre"]),
                             aux=torch.where(veh[..., None], P1, last["aux"]), aux_in=P0,
                             **({"cd_diag": self.cd.diag} if CD_DIAG else {})))
        if getattr(self, "canchor", None) is not None:
            last = outs[-1]
            P0 = last["aux"].detach()
            noise = float(__import__("os").environ.get("AR_NOISE", 0))   # diagnostic: a known error for it to undo
            if noise:
                self.ar_noise = (torch.rand_like(P0) * 2 - 1) * noise
                P0 = P0 + self.ar_noise
            # iterate: read the field where the corner is, the gate gives a step size alpha in [0, 1] (how much of the
            # move to take: 1 where the field is right, 0 where it is unsure); moved corners are read again, up to
            # CA_STEPS times; at inference it stops once every alpha < CA_STOP. Same alpha in training and inference.
            P, steps = P0, []
            for t in range(CA_STEPS):
                Pm, logb, scl = self.canchor.read(self.canchor_preds, P.detach(), to_norm)
                move = Pm - P.detach()
                b = logb.exp()
                z = torch.cat([move / b, logb, scl, (move / b).norm(dim=-1, keepdim=True),
                               torch.full_like(logb[..., :1], float(t))], -1)
                patch = self.canchor.score_patch(self.canchor_preds, P.detach(), to_norm, CornerGate.K, CornerGate.SPACING)
                gl = self.ca_gate(z, patch)                                          # (B, N, 4) gate logits
                g = torch.sigmoid(gl)
                if not self.training and CA_STD_MAX < float("inf"):   # optional: no move where the std is above this (px)
                    g = g * ((b * 2 ** 0.5).norm(dim=-1) < CA_STD_MAX).float()
                if not self.training and CA_K > 0:  # optional fixed rule instead: |move| >= CA_K x its std
                    g = ((move.norm(dim=-1) >= CA_K * (b * 2 ** 0.5).norm(dim=-1))).float()
                steps.append(dict(P=P, move=move, logb=logb, gate_logit=gl))
                P = P + g[..., None] * move
                if not self.training and not bool((g >= CA_STOP).any()):
                    break
            P1 = P
            self.ar_off = (P1 - P0).detach()
            veh = ~ped
            c1 = last["centre"] + (P1.mean(-2) - P0.mean(-2))         # the contact point follows the corners
            if not self.training and CA_CENTRE != "shift":
                # the centre as a diagonal's midpoint (a 3-point label's centre is the midpoint of its two outer
                # labelled corners, the diagonal without the occluded one); diagonals (0, 2) and (1, 3), cyclic order
                var = ((steps[0]["logb"].exp() * 2 ** 0.5) ** 2).sum(-1)          # (B, N, 4) per-corner variance
                m02, m13 = (P1[..., 0, :] + P1[..., 2, :]) / 2, (P1[..., 1, :] + P1[..., 3, :]) / 2
                v02, v13 = var[..., 0] + var[..., 2], var[..., 1] + var[..., 3]
                if CA_CENTRE == "diag":                                # the surer diagonal
                    c1 = torch.where((v02 <= v13)[..., None], m02, m13)
                else:                                                  # "ivar": both, inverse-variance weighted
                    w02 = (1 / v02.clamp_min(1e-6))[..., None]; w13 = (1 / v13.clamp_min(1e-6))[..., None]
                    c1 = (w02 * m02 + w13 * m13) / (w02 + w13)
            outs.append(dict(last, centre=torch.where(veh, c1, last["centre"]),
                             aux=torch.where(veh[..., None], P1, last["aux"]), aux_in=P0, aux_logb=steps[0]["logb"],
                             ca_steps=steps))
        if getattr(self, "cenchor", None) is not None:
            last = outs[-1]
            C0 = last["centre"].detach()[..., None, :]                         # (B, N, 1, 2)
            noise = float(__import__("os").environ.get("AR_NOISE", 0))   # diagnostic: a known error for it to undo
            if noise:
                C0 = C0 + (torch.rand_like(C0) * 2 - 1) * noise
            C, steps = C0, []
            for t in range(CA_STEPS):                  # as the corner read-outs: field move, gated step, read again
                Cm, logb, scl = self.cenchor.read(self.cenchor_preds, C.detach(), to_norm)
                move = Cm - C.detach()
                b = logb.exp()
                z = torch.cat([move / b, logb, scl, (move / b).norm(dim=-1, keepdim=True),
                               torch.full_like(logb[..., :1], float(t))], -1)
                patch = self.cenchor.score_patch(self.cenchor_preds, C.detach(), to_norm, CornerGate.K, CornerGate.SPACING)
                gl = self.ce_gate(z, patch)                                          # (B, N, 1)
                g = torch.sigmoid(gl)
                if not self.training and CE_ALPHA is not None:     # diagnostic: a fixed step instead of the gate
                    g = torch.full_like(g, CE_ALPHA)
                if not self.training and CA_STD_MAX < float("inf"):
                    g = g * ((b * 2 ** 0.5).norm(dim=-1) < CA_STD_MAX).float()
                steps.append(dict(P=C, move=move, logb=logb, gate_logit=gl))
                C = C + g[..., None] * move
                if not self.training and not bool((g >= CA_STOP).any()):
                    break
            C1, c0 = C[..., 0, :], C0[..., 0, :]
            self.ar_off = (C1 - c0).detach()
            veh = ~ped
            outs.append(dict(last, centre=torch.where(veh, C1, last["centre"]),
                             aux=torch.where(veh[..., None], last["aux"] + (C1 - c0)[..., None, :], last["aux"]),
                             aux_in=last["aux"], ce_steps=steps, centre_in=c0))
        if self.refine5:
            last = outs[-1]
            veh = ~ped
            P = torch.cat([last["aux"], last["centre"][..., None, :]], -2).detach()          # (B, N, 5, 2)
            B_, N_ = P.shape[:2]
            ref = to_norm(P)
            grid = ref.reshape(B_, N_ * 5, 1, 2) * 2 - 1
            f5 = sum(F.grid_sample(v, grid, align_corners=False)[..., 0] for v in values)      # (B, d, N*5)
            tok = (f5.transpose(1, 2).reshape(B_, N_, 5, -1) + q[:, :, None, :] + self.r5_role
                   + self.pos(sine_embed(ref)))
            tok = self.r5_enc(tok.reshape(B_ * N_, 5, -1)).reshape(B_, N_, 5, -1)
            P1 = P + torch.tanh(self.h_r5(tok)) * wh[..., None, :] * R5_MAX
            outs.append(dict(last, centre=torch.where(veh, P1[..., 4, :], last["centre"]),
                             aux=torch.where(veh[..., None], P1[..., :4, :], last["aux"])))
        if not self.training and CENTRE_BOX != "off" and getattr(self, "anchor", None) is not None:
            cb, ok = self.anchor.box_centre(self.anchor_preds, outs[-1]["centre"], family, s, pad_top)
            use = ok & (family != 2)
            c0 = outs[-1]["centre"]
            cn = cb if CENTRE_BOX == "box" else (c0 + cb) / 2
            outs[-1] = dict(outs[-1], centre=torch.where(use[..., None], cn, c0))
        return outs


class CandidateHead(nn.Module):
    """Dense proposals for road users YOLO did not box, on the finest decoder features (stride 8, or 4 with p2).

    Per cell: a heat logit per family (vehicle, two-wheeler, pedestrian) peaking at ground contact points (footprint
    centres / feet), and the YOLO-style box such a road user gets, relative to its contact point:
    (log(w / STRIDE), log(h / STRIDE), (box centre x - u) / w, (box centre y - v) / h). The box is learned from
    the labelled objects YOLO did box, so a candidate enters the decoder exactly like a YOLO detection.
    """
    STRIDE = 8                # set by build_head (4 with p2): one model per process
    PEAK_THR = 0.15           # a heat peak's minimum probability (eval_box.py --peak-thr)

    def __init__(self, d=256, width=256):
        super().__init__()
        w = width
        self.tower = nn.Sequential(nn.Conv2d(d, w, 3, padding=1), nn.GroupNorm(32, w), nn.ReLU(),
                                   nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(32, w), nn.ReLU())
        self.heat = nn.Conv2d(w, 3, 1)
        self.box = nn.Conv2d(w, 4, 1)
        nn.init.constant_(self.heat.bias, -2.19)                      # prior 0.1
        nn.init.zeros_(self.box.weight)
        with torch.no_grad():
            self.box.bias.copy_(torch.tensor([math.log(80 / self.STRIDE), math.log(60 / self.STRIDE), 0.0, -0.2]))

    def forward(self, p3):
        t = self.tower(p3)
        return self.heat(t), self.box(t)

    @classmethod
    def decode_box(cls, uv, b):
        """Boxes (..., 4) from contact points (..., 2) and box codes (..., 4)."""
        w, h = cls.STRIDE * b[..., 0].clamp(-3, 6).exp(), cls.STRIDE * b[..., 1].clamp(-3, 6).exp()
        cx, cy = uv[..., 0] + b[..., 2] * w, uv[..., 1] + b[..., 3] * h
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)

    @classmethod
    def peaks(cls, heat, box, pad_top, k=20, thr=None):
        """Top-k local maxima per image -> [(boxes (n,4), family (n,), score (n,), uv (n,2))] (numpy); thr defaults to
        CandidateHead.PEAK_THR (0.15)."""
        thr = cls.PEAK_THR if thr is None else thr
        p = torch.sigmoid(heat)
        keep = (p == F.max_pool2d(p, 3, 1, 1)) & (p > thr)
        p = p * keep
        B, C, H, W = p.shape
        sc, idx = p.view(B, -1).topk(min(k, C * H * W), dim=1)
        out = []
        for b in range(B):
            m = sc[b] > 0
            i = idx[b][m]
            fam, rem = i // (H * W), i % (H * W)
            gy, gx = rem // W, rem % W
            uv = torch.stack([gx.float() * cls.STRIDE + cls.STRIDE / 2, gy.float() * cls.STRIDE + cls.STRIDE / 2 - pad_top], -1)
            bx = cls.decode_box(uv, box[b, :, gy, gx].T)
            out.append((bx.detach().cpu().numpy().astype(np.float32), fam.cpu().numpy().astype(np.int64),
                        sc[b][m].detach().cpu().numpy().astype(np.float32), uv.cpu().numpy()))
        return out


class AnchorHead(nn.Module):
    """YOLO's own anchor-point box head (Detect, one-to-many) on the neck's P3 / P4 / P5, retrained for the 3 families:
    the HBB baseline's head inside this model. Trained with ultralytics' TAL assignment and loss on the labels'
    axis-aligned boxes (train.py: anchor_loss); its gradient reaches the tuned neck (dense one-to-many supervision of
    the shared features, as Co-DETR's auxiliary heads). Its per-cell output also feeds the heatmap (fusion_map): the
    3 family scores and the 4 box-side distances of every level, resampled to the heat grid, detached (the anchor head
    learns from its own loss only), into a zero-initialised 1x1 conv added to the heat branch's input, so training
    starts from the plain heat model."""
    STRIDES = (8.0, 16.0, 32.0)

    def __init__(self, in_ch=(384, 768, 768), nc=3, d=256):
        super().__init__()
        from ultralytics.nn.modules.head import Detect
        self.det = Detect(nc=nc, reg_max=1, end2end=False, ch=tuple(in_ch))
        self.det.stride = torch.tensor(self.STRIDES)
        for s, b in zip(self.STRIDES, self.det.cv3):          # Detect.bias_init: about 0.01 objects per cell
            b[-1].bias.data[:] = math.log(5 / nc / (640 / s) ** 2)
        for a in self.det.cv2:
            a[-1].bias.data[:] = 2.0
        self.fuse = nn.Conv2d(len(in_ch) * (nc + 4), d, 1)
        nn.init.zeros_(self.fuse.weight); nn.init.zeros_(self.fuse.bias)

    def init_from(self, detect):
        """Copy a pretrained Detect's weights where the shapes agree (all but the class logits' last conv)."""
        own = self.det.state_dict()
        src = {k: v for k, v in detect.state_dict().items() if k in own and v.shape == own[k].shape}
        self.det.load_state_dict(src, strict=False)
        return len(src), len(own)

    def forward(self, feats):
        """P3 / P4 / P5 -> ultralytics' training dict {boxes (B, 4, A), scores (B, nc, A), feats}."""
        return self.det.forward_head(list(feats), **self.det.one2many)

    def box_centre(self, preds, centre, family, size, pad_top):
        """For each query (centre (B, N, 2) view px, family (B, N), size (B, N) px): the centre of the box of the
        best-scoring anchor (its own family's score) whose decoded box centre lies within max(4 px, 0.25 size) of the
        query's centre -> (centres (B, N, 2) view px, found (B, N))."""
        pts, st = [], []
        for f, s in zip(preds["feats"], self.STRIDES):
            h, w = f.shape[-2:]
            ys, xs = torch.meshgrid(torch.arange(h, device=f.device) + 0.5, torch.arange(w, device=f.device) + 0.5,
                                    indexing="ij")
            pts.append(torch.stack([xs, ys], -1).reshape(-1, 2) * s)
            st.append(torch.full((h * w,), s, device=f.device))
        A, S = torch.cat(pts), torch.cat(st)                                     # (n, 2) letterbox px, (n,)
        bx = preds["boxes"]                                                      # (B, 4, n) ltrb, strides
        c = A[None] + torch.stack([bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]], -1) / 2 * S[None, :, None]
        c = c - torch.tensor([0.0, float(pad_top)], device=c.device)
        sc = preds["scores"].sigmoid()                                           # (B, nc, n)
        fs = sc.gather(1, family.clamp(0, sc.shape[1] - 1)[:, :, None].expand(-1, -1, sc.shape[2]))   # (B, N, n)
        d = (c[:, None] - centre[:, :, None]).norm(dim=-1)                       # (B, N, n)
        r = (0.25 * size).clamp_min(4.0)[..., None]
        val = torch.where(d < r, fs, torch.full_like(fs, -1.0))
        best = val.argmax(-1)                                                    # (B, N)
        cb = torch.gather(c, 1, best[..., None].expand(-1, -1, 2))
        return cb, val.amax(-1) > 0.05

    def fusion_map(self, preds, size):
        """(B, levels * (nc + 4), H, W) on the heat grid: sigmoid scores and log box-side distances (px) per level."""
        out, a = [], 0
        for f, s in zip(preds["feats"], self.STRIDES):
            B, _, h, w = f.shape
            sc = preds["scores"][:, :, a:a + h * w].reshape(B, -1, h, w).sigmoid()
            bx = (preds["boxes"][:, :, a:a + h * w].reshape(B, 4, h, w).clamp_min(1e-3) * s).log() / 4
            a += h * w
            out.append(F.interpolate(torch.cat([sc, bx], 1), size=size, mode="bilinear", align_corners=False))
        return torch.cat(out, 1).detach()


class AnchorCornerRefine(nn.Module):
    """YOLO's box regression applied to the footprint corners (--anchor-refine). Each of the decoder's final 4 corners
    is an anchor point: the anchor head's box-regression features (Detect.cv2 without its last 1x1 conv) are sampled
    there on P3 / P4 / P5, joined with the object's query, and each corner predicts its own x and y offset as a
    distribution over NB bins within +-R P3 strides (DFL's integral regression: offset = expectation x stride). The
    corners move independently (no parallelogram projection afterwards). Zero-initialised logits: uniform
    distributions, zero offsets, so training starts from the parallelogram."""
    R, NB, STRIDE = 2.0, 17, 8.0

    def __init__(self, c_hid, levels=3, d=256):
        super().__init__()
        self.proj = nn.Linear(c_hid * levels + d, d)
        self.reg = mlp(d, d, 2 * self.NB, 3)
        nn.init.zeros_(self.reg[-1].weight); nn.init.zeros_(self.reg[-1].bias)
        self.register_buffer("bins", torch.linspace(-self.R, self.R, self.NB), persistent=False)

    def forward(self, hid, q, P, to_norm):
        """hid: per level (B, c, h, w); q (B, N, d); P (B, N, 4, 2) view px -> refined corners (B, N, 4, 2)."""
        B, N = P.shape[:2]
        grid = to_norm(P).reshape(B, N * 4, 1, 2) * 2 - 1
        f = torch.cat([F.grid_sample(h, grid, align_corners=False)[..., 0] for h in hid], 1)      # (B, c * L, N * 4)
        f = f.transpose(1, 2).reshape(B, N, 4, -1)
        x = F.gelu(self.proj(torch.cat([f, q[:, :, None].expand(-1, -1, 4, -1)], -1)))
        p = self.reg(x).view(B, N, 4, 2, self.NB).softmax(-1)
        return P + (p * self.bins).sum(-1) * self.STRIDE


class CornerAnchorHead(nn.Module):
    """The anchor map with corners in place of boxes (--corner-anchor).

    Same layout as YOLO's Detect, on P2 / P3 / P4 / P5 (strides 4 / 8 / 16 / 32, so the finest map has the stride-4
    detail): per level a score branch (cv3: Conv3x3, Conv3x3, 1x1 -> 1) and a regression branch (cv2: Conv3x3,
    Conv3x3, 1x1 -> 2 x NB), fully convolutional, every output pixel an anchor point. Instead of the 4 box-side
    distances, a cell regresses where a footprint corner near it really is: (dx, dy) from the cell centre, each a
    distribution over NB bins within +-R strides (DFL, offset = expectation); the score says how good that is;
    2 more channels: log b (px) per axis, the scale of a Laplace distribution of that corner's remaining error
    (std = sqrt(2) b), learned by NLL, so a move can be withheld where the field is unsure (occluded corners).
    Training (train.py corner_anchor_loss): TAL over all levels' cells assigns cells to the labelled corners.
    Use: (1) its maps (sigmoid score, offsets / R strides) are resampled to the heat grid and added to the heat
    branch's input through a zero-initialised 1x1 conv (as the anchor head was); (2) after the decoder, the field is
    read at each decoder corner (bilinear, every level; levels weighted by their score) and the corner moves by it."""
    R, NB = 4.0, 17
    STRIDES = (4.0, 8.0, 16.0, 32.0)

    def __init__(self, in_ch=(384, 384, 768, 768), d=256, strides=None):
        super().__init__()
        from ultralytics.nn.modules.conv import Conv
        if strides is not None:
            self.STRIDES = tuple(strides)
        c2 = c3 = max(64, in_ch[0] // 4)
        self.cv2 = nn.ModuleList(nn.Sequential(Conv(x, c2, 3), Conv(c2, c2, 3), nn.Conv2d(c2, 2 * self.NB + 2, 1)) for x in in_ch)
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, 1, 1)) for x in in_ch)
        for a, b in zip(self.cv2, self.cv3):
            nn.init.zeros_(a[-1].weight); nn.init.zeros_(a[-1].bias)              # uniform bins: zero offsets
            a[-1].bias.data[-2:] = math.log(2.0)                                  # scale 2 px
            nn.init.constant_(b[-1].bias, math.log(0.01 / 0.99))
        self.fuse = nn.Conv2d(len(in_ch) * 3, d, 1)
        nn.init.zeros_(self.fuse.weight); nn.init.zeros_(self.fuse.bias)
        self.register_buffer("bins", torch.linspace(-self.R, self.R, self.NB), persistent=False)

    def forward(self, feats):
        """P2..P5 -> [(score logits (B, 1, h, w), bin logits (B, 2 * NB, h, w))] per level."""
        return [(c3(f), c2(f)) for c2, c3, f in zip(self.cv2, self.cv3, feats)]

    def offsets(self, reg, stride):
        """Bin logits (+ the 2 log-scale channels) -> offsets (B, 2, h, w) in px."""
        B, _, h, w = reg.shape
        p = reg[:, :2 * self.NB].reshape(B, 2, self.NB, h, w).softmax(2)
        return (p * self.bins[:, None, None]).sum(2) * stride

    def fusion_map(self, preds, size):
        out = []
        for (sc, reg), s in zip(preds, self.STRIDES):
            m = torch.cat([sc.sigmoid(), self.offsets(reg, s) / (self.R * s)], 1)
            out.append(F.interpolate(m, size=size, mode="bilinear", align_corners=False))
        return torch.cat(out, 1).detach()

    def score_patch(self, preds, P, to_norm, k=16, spacing=4.0):
        """The levels' scores (sigmoid) on a k x k grid of `spacing` px centred on each point P (B, N, Q, 2)
        -> (B, N, Q, levels, k, k), bilinear."""
        B, N, Q = P.shape[:3]
        r = (torch.arange(k, device=P.device, dtype=P.dtype) - (k - 1) / 2) * spacing
        dy, dx = torch.meshgrid(r, r, indexing="ij")
        pts = P.reshape(B, N * Q, 1, 1, 2) + torch.stack([dx, dy], -1)                  # (B, N*Q, k, k, 2)
        grid = to_norm(pts).reshape(B, N * Q * k, k, 2) * 2 - 1
        out = [torch.sigmoid(F.grid_sample(sc, grid, align_corners=False)) for sc, _ in preds]   # (B, 1, N*4*k, k)
        return torch.cat(out, 1).reshape(B, -1, N, Q, k, k).permute(0, 2, 3, 1, 4, 5)

    def read(self, preds, P, to_norm):
        """Corners P (B, N, 4, 2) view px -> (P moved by the field read there, log b (B, N, 4, 2) of the moved corner,
        the levels' score logits there (B, N, 4, L)); bilinear, levels weighted by their score."""
        B, N, Q = P.shape[:3]
        grid = to_norm(P).reshape(B, N * Q, 1, 2) * 2 - 1
        num, lb, den, scl = 0.0, 0.0, 0.0, []
        for (sc, reg), s in zip(preds, self.STRIDES):
            sl = F.grid_sample(sc, grid, align_corners=False)[..., 0]                         # (B, 1, N*4)
            scl.append(sl)
            w = torch.sigmoid(sl)
            off = F.grid_sample(self.offsets(reg, s), grid, align_corners=False)[..., 0]     # (B, 2, N*4)
            lgb = F.grid_sample(reg[:, -2:], grid, align_corners=False)[..., 0]             # (B, 2, N*4)
            num, lb, den = num + w * off, lb + w * lgb, den + w
        d = den.clamp_min(1e-6)
        move = (num / d).transpose(1, 2).reshape(B, N, Q, 2)
        logb = (lb / d).clamp(-3, 5).transpose(1, 2).reshape(B, N, Q, 2)
        scl = torch.cat(scl, 1).transpose(1, 2).reshape(B, N, Q, -1)
        return P + move, logb, scl


class CornerGate(nn.Module):
    """Whether a corner should take the move the corner-anchor field proposes, per corner and step.
    Inputs: the point's own read-out (move / scale (2), log scale (2), the 4 levels' scores (4), |move / scale|, the
    step) and the neighbourhood: the 4 levels' corner scores on a K x K grid of SPACING px around the corner (64 x 64
    px), encoded by a small CNN (16 -> 8 -> 4 cells) to 64 numbers. An MLP on both gives the gate logit; it starts open
    (zero last layer, bias 2: p 0.88)."""
    K, SPACING = 16, 4.0

    def __init__(self, levels=4, n_point=10, h=64):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(levels, 16, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                                 nn.Flatten(), nn.Linear(32 * (self.K // 4) ** 2, h), nn.ReLU())
        self.mlp = mlp(n_point + h, h, 1, 3)
        nn.init.zeros_(self.mlp[-1].weight); nn.init.constant_(self.mlp[-1].bias, 2.0)

    def forward(self, z, patch):
        """z (B, N, Q, n_point), patch (B, N, Q, levels, K, K) -> gate logits (B, N, Q)."""
        B, N, Q = z.shape[:3]
        e = self.cnn(patch.reshape(B * N * Q, *patch.shape[3:])).reshape(B, N, Q, -1)
        return self.mlp(torch.cat([z, e], -1))[..., 0]


class CornerDet(nn.Module):
    """YOLO's box regression, transferred to the footprint corners (--corner-det).

    YOLO (Detect + TAL + DFL): every cell of a feature map is an anchor point; a classification branch scores it and a
    box branch regresses the box from it, each side as a distribution over bins (DFL, offset = expectation). In
    training, TAL picks for each object the top-k anchors by score^0.5 * IoU^6 among those inside the object, and the
    normalised alignment is the score target; box loss (CIoU + DFL) on those anchors. At inference the best-scoring
    anchors give the box.
    Here the objects are the vehicle corners: each cell of a stride-4 map is an anchor point that scores "a footprint
    corner is near" and regresses that corner's (dx, dy) from the cell centre, each a distribution over NB bins of
    BW strides within +-R strides (DFL). The map is fine on purpose: the neck's stride-4 level (P2: 2 convs + 1 C3k2
    deep, texture), the decoder's stride-4 values (semantics), and an image stem at stride 2 folded into stride 4
    (pixel_unshuffle), so sub-cell detail is in the features. Two branches of 2 conv3x3 each (as Detect's cv2 / cv3).
    Inference: around each of the decoder's 4 corners, the cells within WIN cells; the one with the best score plus
    a Gaussian prior (PRIOR strides) around the decoder's corner gives the refined corner.
    Training (train.py corner_det_loss): TAL on all labelled vehicle corners with OKS in place of IoU."""
    STRIDE, R, BW, WIN, PRIOR = 4.0, 4.0, 0.25, 3, 1.5

    def __init__(self, c_p2, d=256, c=128):
        super().__init__()
        self.NB = int(round(2 * self.R / self.BW)) + 1
        gn = lambda n: nn.GroupNorm(8, n)
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1), gn(32), nn.SiLU(), nn.Conv2d(32, 32, 3, 1, 1), gn(32), nn.SiLU())
        self.inp = nn.Sequential(nn.Conv2d(32 * 4 + c_p2 + d, c, 1), gn(c), nn.SiLU())
        tower = lambda: nn.Sequential(nn.Conv2d(c, c, 3, 1, 1), gn(c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1), gn(c), nn.SiLU())
        self.t_cls, self.t_reg = tower(), tower()
        self.cls = nn.Conv2d(c, 1, 1)
        self.reg = nn.Conv2d(c, 2 * self.NB, 1)
        nn.init.constant_(self.cls.bias, math.log(0.01 / 0.99))
        nn.init.zeros_(self.reg.weight); nn.init.zeros_(self.reg.bias)            # uniform bins: zero offsets
        self.register_buffer("bins", torch.linspace(-self.R, self.R, self.NB), persistent=False)

    def forward(self, img, p2, v0):
        """Letterboxed image (B, 3, H, W), P2 (B, c, H/4, W/4), stride-4 values (B, d, H/4, W/4) -> score logits
        (B, 1, H/4, W/4), bin logits (B, 2 * NB, H/4, W/4)."""
        s = F.pixel_unshuffle(self.stem(img), 2)
        x = self.inp(torch.cat([s, p2, v0], 1))
        return self.cls(self.t_cls(x)), self.reg(self.t_reg(x))

    def offsets(self, reg):
        """Bin logits -> (B, H, W, 2) offsets in px (the expectation over the bins)."""
        B, _, H, W = reg.shape
        p = reg.view(B, 2, self.NB, H, W).softmax(2)
        return ((p * self.bins[:, None, None]).sum(2) * self.STRIDE).permute(0, 2, 3, 1)

    def cells(self, P, pad_top, H, W, win):
        """Cells within win of points P (..., 2) view px -> flat index (..., K), centres (..., K, 2) view px, in-map."""
        S = self.STRIDE
        r = torch.arange(-win, win + 1, device=P.device)
        dy, dx = torch.meshgrid(r, r, indexing="ij")
        gx = torch.floor(P[..., 0] / S).long()[..., None] + dx.reshape(-1)
        gy = torch.floor((P[..., 1] + pad_top) / S).long()[..., None] + dy.reshape(-1)
        ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
        gx, gy = gx.clamp(0, W - 1), gy.clamp(0, H - 1)
        ctr = torch.stack([gx * S + S / 2, gy * S + S / 2 - pad_top], -1).float()
        return gy * W + gx, ctr, ok

    def refine(self, cls, reg, P, pad_top):
        """Decoder corners P (B, N, 4, 2) view px -> refined corners."""
        B, _, H, W = cls.shape
        idx, ctr, ok = self.cells(P, pad_top, H, W, self.WIN)                    # (B, N, 4, K)
        flat = idx.reshape(B, -1)
        lg = cls.reshape(B, -1).gather(1, flat).view_as(idx)
        off = self.offsets(reg).reshape(B, -1, 2).gather(1, flat[..., None].expand(-1, -1, 2)).view(*idx.shape, 2)
        pos = ctr + off
        lg = lg.masked_fill(~ok, -1e4)
        # the score alone often picks a neighbouring corner (on a small car, corners are a few cells apart): rank by
        # score + a Gaussian prior around the decoder's corner (sigma PRIOR strides), keep the best (YOLO keeps one box)
        rank = lg - ((pos - P[..., None, :]) ** 2).sum(-1) / (2 * (self.STRIDE * self.PRIOR) ** 2)
        best = rank.argmax(-1, keepdim=True)
        out = pos.gather(-2, best[..., None].expand(*best.shape, 2))[..., 0, :]
        out = torch.where(ok.any(-1, keepdim=True), out, P)  # a corner with no cell in the map stays where it was
        if CD_DIAG:                                        # other ways to read the same maps (train.py logs each)
            lg1 = lg.clone()
            near = (ctr - P[..., None, :]).norm(dim=-1).argmin(-1, keepdim=True)
            d2 = ((pos - P[..., None, :]) ** 2).sum(-1)
            prox = lg - d2 / (2 * (self.STRIDE * 1.5) ** 2)
            pick = lambda i: pos.gather(-2, i[..., None, None].expand(*i.shape, 1, 2))[..., 0, :]
            self.diag = dict(top1=pick(lg1.argmax(-1)), nearest=pick(near[..., 0]), prox=pick(prox.argmax(-1)),
                             win=torch.where(ok[..., None], pos, torch.full_like(pos, 1e6)))
        return out


def cyclic(quad):
    """Corners (..., 4, 2) of an unordered set put in cyclic order (by angle about their mean), for drawing."""
    d = quad - quad.mean(-2, keepdims=True)
    order = np.argsort(np.arctan2(d[..., 1], d[..., 0]), axis=-1)
    return np.take_along_axis(quad, order[..., None], axis=-2)


def build_head(args):
    """Head from a checkpoint's (or the command line's) arguments."""
    in_ch = tuple(args.get("in_ch", (384, 768, 768)))          # YOLO26x's P3/P4/P5 channels unless recorded
    CandidateHead.STRIDE = 4 if args.get("p2") else 8
    if args.get("v2"):
        return FootprintHeadV2(in_ch=in_ch, adapters=args.get("adapters", False), corner_mode=args.get("corner_mode", "queries"),
                               candidates=args.get("candidates", False) or args.get("heat_only", False),
                               heat_only=args.get("heat_only", False), refine=args.get("refine", False),
                               refine5=args.get("refine5", False), p2=args.get("p2", False),
                               anchor=args.get("anchor_head", False), anchor_refine=args.get("anchor_refine", False),
                               corner_det=args.get("corner_det", False), corner_anchor=args.get("corner_anchor", False),
                               ca_fuse=not args.get("ca_no_fuse", False), centre_anchor=args.get("centre_anchor", False),
                               ce_levels=args.get("ce_levels", 4), obj_sa=not args.get("no_obj_sa", False),
                               attn_offsets=args.get("attn_offsets") or "box",
                               hbb_head=args.get("hbb_mode") == "decoder")
    return FootprintHead(in_ch=in_ch, adapters=args.get("adapters", False), quad_centre=args.get("quad_centre", False))
