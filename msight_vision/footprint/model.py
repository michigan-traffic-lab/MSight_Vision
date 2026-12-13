"""The footprint detector: YOLO26x image network (tuned, with a stride-4 level) + a heatmap of road users + a
deformable-attention decoder that predicts each one's ground contact point, footprint, covariance and validity.

Image network (TunableYOLO). YOLO26x's layers 1 .. (Detect - 1) are fine-tuned with the head (BatchNorm statistics
frozen: eval mode); the Detect layer's three inputs P3 / P4 / P5 (strides 8 / 16 / 32) plus, with p2, the output of
layer P2_LAYER (stride 4) are the features. A frozen copy of the original YOLO still runs in training: its boxes
supervise the heatmap's box codes (losses.dense_losses) and it fixes the letterbox geometry.

Head (FootprintHead):
  features    side adapters (zero-initialised low-rank residual convs) and 1x1 projections to d = 256 per level; the
              stride-4 level is fused with the upsampled stride-8 one (FPN style: P2 alone is too shallow)
  anchor      YOLO's own anchor-point box head (Detect, one-to-many) on P3 - P5, retrained for 3 families with TAL on the
              labels' axis-aligned boxes (losses.anchor_loss). Its per-cell scores and box sides are resampled to the
              heat grid and added, detached, through a zero-initialised 1x1 conv to the finest decoder level: dense
              one-to-many supervision of the shared features, as in Co-DETR's auxiliary heads.
  cand        CandidateHead: on the finest level (stride 4 with p2), a heat logit per family (vehicle, two-wheeler,
              pedestrian) peaking at ground contact points (CenterNet style), and a box code per cell. The top-k local
              maxima are the decoder's queries: no YOLO boxes are used as queries at inference.
  decoder     3 layers (Deformable DETR, Zhu et al. 2021): self-attention among the queries of a view, multi-scale
              deformable cross-attention around the current contact-point estimate (offsets scaled by the query's
              box), FFN. Each layer outputs
                centre  ground contact point in view px (vehicle: footprint centre; pedestrian: feet)
                aux     4 footprint corners in view px (pedestrians: the head, repeated)
                cov_L   Cholesky factor of the contact point's 2x2 covariance on the normalized ground
                valid   logit of "a real road user"
How the 4 footprint corners are produced (corner_mode). The labels have no corner order, so both modes are order-free:
  "coupled" (production)  4 corner sub-queries (instance query + a shared corner embedding + the position of their
              corner) attend to each other and, by deformable attention, around their corner; each proposes a move
              of its corner. The moved points go through an order-free projection to a parallelogram (power sums ->
              coefficients S, P of w^4 - S w^2 + P -> its 4 roots c +- u, c +- v), and the next layer's sub-queries sit
              at that parallelogram's corners, so where the 4 look is always one shape. The sub-queries share weights
              (the roots have no fixed order, so a corner cannot own parameters without bringing an order back).
  "poly"      no sub-queries: the instance query regresses the contact point c and the complex coefficients S, P (in
              box units); the corners are the roots c +- u, c +- v of w^4 - S w^2 + P.
Pedestrians in both modes: contact point = box bottom centre + a residual within PED_RES box sizes; head from the
instance query.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import ground_of_view_px, ray_of_px

COCO_FAMILY = {"person": 2, "bicycle": 1, "motorcycle": 1, "car": 0, "bus": 0, "truck": 0}
COCO_KEEP = [0, 1, 2, 3, 5, 7]                        # the COCO classes of road users
ANCHOR_UP = torch.tensor([0.30, 0.15, 0.0])           # query start = box bottom centre raised by this share of its height
YOLO_CONF = 0.25          # the frozen YOLO's detection threshold (its boxes supervise the box codes in training)
P2_LAYER = 2              # the YOLO26 / YOLO11 layer whose output is the stride-4 map (C3k2 after two stride-2 convs)
P2_LAYER_RTDETR = 1       # RT-DETR (HGNetV2): the first HGBlock after the stride-4 stem


def ultra_model(weights):
    """An ultralytics model object for YOLO or RT-DETR weights (RT-DETR needs its own class for predict)."""
    from pathlib import Path
    from ultralytics import RTDETR, YOLO
    return RTDETR(weights) if "rtdetr" in Path(weights).name else YOLO(weights)


def p2_layer(weights):
    from pathlib import Path
    return P2_LAYER_RTDETR if "rtdetr" in Path(weights).name else P2_LAYER
PED_RES = 0.15            # max pedestrian contact-point shift from the box bottom centre (box sizes)


# ------------------------------------------------------------------------------------------------ image network
class FrozenYOLO:
    """The original YOLO, frozen and in eval mode, run through its own predict(): its detections and letterbox."""

    def __init__(self, weights, device="cuda", imgsz=640):
        self.imgsz = imgsz
        self.yolo = ultra_model(weights)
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
        """BGR images (same size) -> (dets per image [(xyxy (n, 4), family (n,), score (n,))], features, pad_top,
        letterboxed input (H, W))."""
        res = self.yolo.predict(imgs, imgsz=self.imgsz, conf=YOLO_CONF, classes=COCO_KEEP, verbose=False,
                                device=self.device)
        feats = [f.clone() for f in self._feat]                       # out of inference mode -> usable by autograd
        H = imgs[0].shape[0]
        pad_top = (self._inp[2] - H) / 2
        assert self._inp[3] == imgs[0].shape[1], "views must be imgsz wide (no letterbox scaling)"
        dets = []
        for r in res:
            b = r.boxes
            fam = np.array([COCO_FAMILY[self.names[int(c)]] for c in b.cls.cpu().numpy()], np.int64)
            dets.append((b.xyxy.cpu().numpy().astype(np.float32), fam, b.conf.cpu().numpy().astype(np.float32)))
        return dets, feats, pad_top, self._inp[2:]

    def weights_digest(self):
        """A hash of the frozen weights (train.py checks they never change)."""
        import hashlib
        h = hashlib.sha256()
        for k, v in sorted(self.yolo.model.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()


class TunableYOLO(FrozenYOLO):
    """YOLO whose layers neck_from .. (Detect - 1) train with the head. The frozen parent still gives the detections
    (box-code supervision) and the letterbox geometry; the features come from the tuned copy, run with gradients.
    BatchNorm statistics stay frozen (eval mode); conv weights train. p2: the stride-4 map of layer P2_LAYER is
    returned as a 4th, finest level (small and far road users)."""

    def __init__(self, weights, device="cuda", imgsz=640, neck_from=1, state=None, p2=True):
        super().__init__(weights, device, imgsz)
        self.tune = ultra_model(weights).model.to(device).eval()
        n = len(self.tune.model)
        for i, layer in enumerate(self.tune.model):
            for p in layer.parameters():
                p.requires_grad_(neck_from <= i < n - 1)
        if state is not None:
            self.tune.load_state_dict(state, strict=False)
        self._tfeat, self._p2 = None, None
        self.tune.model[-1].register_forward_hook(lambda m, i, o: setattr(self, "_tfeat", list(i[0])))
        self.p2 = p2
        if p2:
            self.tune.model[p2_layer(weights)].register_forward_hook(lambda m, i, o: setattr(self, "_p2", o))

    def parameters(self):
        return [p for p in self.tune.parameters() if p.requires_grad]

    def tuned_state(self):
        """The trained YOLO weights (stored in the checkpoint as "yolo_tuned")."""
        return {k: v.detach().cpu() for k, v in self.tune.named_parameters() if v.requires_grad}

    def __call__(self, imgs):
        dets, _, pad_top, inp_hw = super().__call__(imgs)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs)[..., ::-1])).to(self.device).permute(0, 3, 1, 2).float() / 255
        pt = int(pad_top)
        x = F.pad(x, (0, 0, pt, int(inp_hw[0]) - x.shape[2] - pt), value=114 / 255)      # predict()'s letterbox
        self.tune(x)
        return dets, ([self._p2] if self.p2 else []) + self._tfeat, pad_top, inp_hw

    def feature_channels(self):
        _, feats, _, _ = self([np.zeros((self.imgsz, self.imgsz, 3), np.uint8)])
        return [int(f.shape[1]) for f in feats]


class RfDetrPyramid(nn.Module):
    """RF-DETR's encoder (windowed DINOv2, COCO-detection-pretrained in RF-DETR) and a simple pyramid on its 4 exported
    blocks, all at stride 16: shallow to deep -> P2 / P3 / P4 / P5 (as DPT: the shallower block for the finer level),
    2 and 1 transposed convs up, identity, a stride-2 conv down. (From the research code, --backbone rfdetr_m.)"""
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
    """RF-DETR-M's image network in place of YOLO: its COCO-trained encoder + RfDetrPyramid (P2 - P5). The new pyramid
    layers train at the head's learning rate (extra_parameters), the encoder at the backbone rate (parameters).
    A frozen YOLO teacher boxes the view only to supervise the heatmap's box codes in training (as the frozen YOLO does
    for the YOLO image networks); teacher=None at inference. Same call signature as TunableYOLO."""

    def __init__(self, device="cuda", teacher=None, imgsz=640, state=None):
        from rfdetr import RFDETRMedium
        enc = RFDETRMedium(resolution=imgsz, device="cpu").model.model.backbone[0].encoder
        self.net = RfDetrPyramid(enc)
        if state is not None:
            self.net.load_state_dict({k: v.float() for k, v in state.items()})
        self.net.to(device).eval()            # LayerNorm / GroupNorm only: eval mode just turns off dropout
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        self.teacher = FrozenYOLO(teacher, device, imgsz=imgsz) if teacher else None
        self.device, self.imgsz = device, imgsz

    def __call__(self, imgs):
        if self.teacher is not None:
            dets = self.teacher(imgs)[0]
        else:
            dets = [(np.zeros((0, 4), np.float32), np.zeros(0, np.int64), np.zeros(0, np.float32)) for _ in imgs]
        x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs)[..., ::-1])).to(self.device).permute(0, 3, 1, 2).float() / 255
        feats = self.net((x - self.mean) / self.std)
        return dets, list(feats), 0.0, (x.shape[2], x.shape[3])

    def feature_channels(self):
        return list(RfDetrPyramid.OUT)

    def parameters(self):
        return list(self.net.enc.parameters())

    def extra_parameters(self):
        return [p for n, p in self.net.named_parameters() if not n.startswith("enc.")]

    def tuned_state(self):
        return {k: v.detach().cpu() for k, v in self.net.state_dict().items()}

    def weights_digest(self):
        return self.teacher.weights_digest() if self.teacher is not None else "no-teacher"


def load_backbone(ck, weights_dir, device="cuda", imgsz=None):
    """The image network of a checkpoint: the base YOLO (weights_dir / the file name in args["weights"]) with the
    checkpoint's tuned weights."""
    from pathlib import Path
    a = ck["args"]
    if a.get("family") == "rfdetr":
        return RfDetrBackbone(device, teacher=None, imgsz=imgsz or a.get("view_width", 640), state=ck["yolo_tuned"])
    wpath = str(Path(weights_dir) / Path(a.get("weights", "yolo26x.pt")).name)
    return TunableYOLO(wpath, device, imgsz=imgsz or a.get("view_width", 640), neck_from=a["tune_neck"],
                       state={k: v.float() for k, v in ck["yolo_tuned"].items()}, p2=a.get("p2", False))


# ------------------------------------------------------------------------------------------------ building blocks
class SideAdapter(nn.Module):
    def __init__(self, c, r=64):
        super().__init__()
        self.down = nn.Conv2d(c, r, 1)
        self.dw = nn.Conv2d(r, r, 3, padding=1, groups=r)
        self.up = nn.Conv2d(r, c, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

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
    """Multi-scale deformable attention; sampling offsets are fractions of the query's box."""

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
        nn.init.zeros_(self.att.weight)
        nn.init.zeros_(self.att.bias)
        self.pre = None           # inference (detector.py): the value maps projected beforehand, per level

    def forward(self, q, ref, scale, values):
        """q (B, N, d); ref, scale (B, N, 2) in [0, 1] image coordinates; values: per level (B, d, H, W)."""
        B, N, _ = q.shape
        Hh, P, dh = self.Hh, self.P, self.d // self.Hh
        off = self.off(q).view(B, N, Hh, self.L, P, 2)
        att = self.att(q).view(B, N, Hh, self.L * P).softmax(-1).view(B, N, Hh, self.L, P)
        loc = ref[:, :, None, None, None, :] + off / P * scale[:, :, None, None, None, :] * 0.5
        out = 0
        for lv, v in enumerate(values):
            Hl, Wl = v.shape[-2:]
            if self.pre is not None:
                v = self.pre[lv].reshape(B * Hh, dh, Hl, Wl)
            else:
                v = self.val(v.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B * Hh, dh, Hl, Wl)
            grid = loc[:, :, :, lv].permute(0, 2, 1, 3, 4).reshape(B * Hh, N, P, 2) * 2 - 1
            s = F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=False)   # (B*Hh, dh, N, P)
            w = att[:, :, :, lv].permute(0, 2, 1, 3).reshape(B * Hh, 1, N, P)
            out = out + (s * w).sum(-1)
        out = out.view(B, Hh, dh, N).permute(0, 3, 1, 2).reshape(B, N, self.d)
        return self.out(out)

    def project(self, values):
        """The value maps of this layer, (B, d, H, W) per level: the query-independent part of forward."""
        return [F.conv2d(v, self.val.weight[:, :, None, None], self.val.bias) for v in values]


def sine_embed(xy, d=256, temp=10000):
    """(..., 2) in [0, 1] -> (..., d)."""
    n = d // 4
    dim = temp ** (torch.arange(n, device=xy.device, dtype=torch.float32) / n)
    p = xy[..., None] * 2 * math.pi / dim
    return torch.cat([p[..., 0, :].sin(), p[..., 0, :].cos(), p[..., 1, :].sin(), p[..., 1, :].cos()], -1)


def mlp(i, h, o, n=2):
    layers = []
    for k in range(n):
        layers += [nn.Linear(i if k == 0 else h, h if k < n - 1 else o)] + ([nn.ReLU()] if k < n - 1 else [])
    return nn.Sequential(*layers)


class DecoderLayer(nn.Module):
    def __init__(self, d=256, heads=8, ff=1024, levels=3, points=4):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = MSDeformAttn(d, levels, heads, points)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, pos, ref, scale, values, pad_mask):
        x = q + pos
        q = self.n1(q + self.sa(x, x, q, key_padding_mask=pad_mask, need_weights=False)[0])
        q = self.n2(q + self.ca(q + pos, ref, scale, values))
        return self.n3(q + self.ff(q))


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
    return c[..., None, :] + torch.view_as_real(poly_roots(S, P)) * s[..., None, None]


def poly_roots(S, P):
    """The 4 roots u, v, -u, -v of w^4 - S w^2 + P (complex), cyclic: u and v are half-diagonals."""
    disc = csqrt(S * S - 4 * P)
    u, v = csqrt((S + disc) / 2), csqrt((S - disc) / 2)
    return torch.stack([u, v, -u, -v], -1)


# ------------------------------------------------------------------------------------------------ dense heads
class CandidateHead(nn.Module):
    """Per cell of the finest decoder level: a heat logit per family (vehicle, two-wheeler, pedestrian) peaking at
    ground contact points, and the box such a road user gets, relative to its contact point:
    (log(w / STRIDE), log(h / STRIDE), (box centre x - u) / w, (box centre y - v) / h). The box sets the query's scale
    (deformable-attention offsets, geometry features)."""
    STRIDE = 8                # set by build_head (4 with p2)
    PEAK_THR = 0.15           # a heat peak's minimum probability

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

    def forward(self, x):
        t = self.tower(x)
        return self.heat(t), self.box(t)

    @classmethod
    def decode_box(cls, uv, b):
        """Boxes (..., 4) from contact points (..., 2) and box codes (..., 4)."""
        w, h = cls.STRIDE * b[..., 0].clamp(-3, 6).exp(), cls.STRIDE * b[..., 1].clamp(-3, 6).exp()
        cx, cy = uv[..., 0] + b[..., 2] * w, uv[..., 1] + b[..., 3] * h
        return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)

    @classmethod
    def peaks(cls, heat, box, pad_top, k=60, thr=None):
        """Top-k local maxima per image -> [(boxes (n, 4), family (n,), score (n,), uv (n, 2))] (numpy)."""
        thr = cls.PEAK_THR if thr is None else thr
        p = torch.sigmoid(heat)
        p = p * ((p == F.max_pool2d(p, 3, 1, 1)) & (p > thr))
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
    """YOLO's anchor-point box head (ultralytics Detect, one-to-many branch) on P3 / P4 / P5 for the 3 families,
    trained with ultralytics' TAL assignment and loss (losses.anchor_loss). Its output feeds the heatmap (fusion_map):
    the 3 family scores and the 4 box-side distances of every level, resampled to the heat grid and detached (the
    anchor head learns from its own loss only), into a zero-initialised 1x1 conv, so training starts from the plain
    heat model. It is not used as a detector: its value is the dense supervision of the shared features."""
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
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def init_from(self, detect):
        """Copy a pretrained Detect's weights where the shapes agree (all but the class logits' last conv)."""
        own = self.det.state_dict()
        src = {k: v for k, v in detect.state_dict().items() if k in own and v.shape == own[k].shape}
        self.det.load_state_dict(src, strict=False)
        return len(src), len(own)

    def forward(self, feats):
        """P3 / P4 / P5 -> ultralytics' training dict {boxes (B, 4, A), scores (B, nc, A), feats}."""
        return self.det.forward_head(list(feats), **self.det.one2many)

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


# ------------------------------------------------------------------------------------------------ the head
class FootprintHead(nn.Module):
    N_GEO = 11

    def __init__(self, in_ch=(384, 384, 768, 768), d=256, layers=3, adapters=True, corner_mode="coupled", p2=True,
                 anchor=True):
        super().__init__()
        assert corner_mode in ("coupled", "poly"), corner_mode
        self.adapters = nn.ModuleList([SideAdapter(c) for c in in_ch]) if adapters else None
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, d, 1), nn.GroupNorm(32, d)) for c in in_ch])
        self.fam = nn.Embedding(3, d)
        self.geo = mlp(self.N_GEO, d, d)
        self.pos = mlp(d, d, d)
        self.layers = nn.ModuleList([DecoderLayer(d, levels=len(in_ch)) for _ in range(layers)])
        self.h_centre = nn.ModuleList([mlp(d, d, 2, 3) for _ in range(layers)])
        self.h_aux = nn.ModuleList([mlp(d, d, 8, 3) for _ in range(layers)])    # pedestrians: the head (first 2)
        self.h_cov = nn.ModuleList([mlp(d, d, 3, 2) for _ in range(layers)])
        self.h_valid = nn.ModuleList([nn.Linear(d, 1) for _ in range(layers)])
        for h in self.h_centre:
            nn.init.zeros_(h[-1].weight)
            nn.init.zeros_(h[-1].bias)
        for h in self.h_cov:
            nn.init.zeros_(h[-1].weight)
            with torch.no_grad():
                h[-1].bias.copy_(torch.tensor([math.log(0.05), 0.0, math.log(0.05)]))
        # prior footprint shape (box units, around the start point): the 4 corner sub-queries' distinct starts
        self.aux_init = nn.Parameter(torch.tensor([[1, 0.3], [-1, 0.3], [-1, -0.3], [1, -0.3]], dtype=torch.float32).flatten() * 0.6)
        self.p2 = p2
        self.anchor = AnchorHead(in_ch[-3:], d=d) if anchor else None
        self.anchor_preds = None          # the anchor head's last output, for its loss
        if p2:
            # the stride-4 map is shallow (two convs + one C3k2 deep): FPN-style, the upsampled P3 values bring the
            # semantics, a 3x3 conv merges them with the fine detail
            self.p2_fuse = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GroupNorm(32, d))
        self.corner_mode = corner_mode
        self.cand = CandidateHead(d, width=128 if p2 else d)
        if corner_mode == "coupled":
            self.corner_layers = nn.ModuleList([CornerLayer(d, levels=len(in_ch)) for _ in range(layers)])
            self.corner_emb = nn.Parameter(torch.zeros(d))
            self.h_point = nn.ModuleList([mlp(d, d, 2, 3) for _ in range(layers)])
            for h in self.h_point:
                nn.init.zeros_(h[-1].weight)
                nn.init.zeros_(h[-1].bias)
        else:
            # start from the prior footprint shape (aux_init) expressed as S, P
            z = torch.view_as_complex(self.aux_init.detach().view(4, 2).contiguous() * 0.5)
            S0 = 0.5 * (z ** 2).sum()
            P0 = 0.5 * (S0 ** 2 - 0.5 * (z ** 4).sum())
            self.h_poly = nn.ModuleList([mlp(d, d, 4, 3) for _ in range(layers)])
            for h in self.h_poly:
                nn.init.zeros_(h[-1].weight)
                with torch.no_grad():
                    h[-1].bias.copy_(torch.tensor([S0.real, S0.imag, P0.real, P0.imag]))

    @staticmethod
    def geometry(boxes, M, score, img_wh):
        """Per-query geometry features (B, N, N_GEO): box shape and position, how far from the nadir the box bottom
        is on the ground and how steeply the box top's ray looks down (through M), and the query's score."""
        W, H = img_wh
        x0, y0, x1, y1 = boxes.unbind(-1)
        w, h = (x1 - x0).clamp_min(1), (y1 - y0).clamp_min(1)
        cx = (x0 + x1) / 2
        g_bot = ground_of_view_px(M, torch.stack([cx, y1], -1)).norm(dim=-1).clamp(0, 10)
        ray_top = ray_of_px(M, torch.stack([cx, y0], -1))
        return torch.stack([cx / W, (y0 + y1) / 2 / H, w / W, h / H, (w / h).log(), g_bot / 5, (g_bot + 1e-3).log(),
                            ray_top[..., 2], score, x0 / W, y1 / H], -1)

    def features(self, feats):
        """Decoder features (B, d, H, W) per level: side adapters, projections, P2 fusion, and the anchor head's output
        fused into the finest level (which the heat branch reads)."""
        raw = feats
        if self.adapters is not None:
            feats = [a(f) for a, f in zip(self.adapters, feats)]
        values = [p(f) for p, f in zip(self.proj, feats)]
        if self.p2:
            v0, v1 = values[0], values[1]
            values[0] = self.p2_fuse(v0 + F.interpolate(v1, size=v0.shape[-2:], mode="nearest"))
        if self.anchor is not None:
            self.anchor_preds = self.anchor(raw[-3:])
            values[0] = values[0] + self.anchor.fuse(self.anchor.fusion_map(self.anchor_preds, values[0].shape[-2:]))
        return values

    def forward(self, feats, pad_top, inp_hw, boxes, family, score, M, img_wh, pad_mask, values=None):
        """boxes (B, N, 4) view px (the queries' boxes), family, score (B, N); M (B, 3, 3); pad_mask (B, N) True =
        padding. Returns one dict per decoder layer: centre (B, N, 2), aux (B, N, 4, 2), cov_L (B, N, 2, 2),
        valid (B, N)."""
        if values is None:
            values = self.features(feats)
        Hin, Win = inp_hw
        to_norm = lambda uv: torch.stack([uv[..., 0] / Win, (uv[..., 1] + pad_top) / Hin], -1)   # noqa: E731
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
        coupled = self.corner_mode == "coupled"
        if coupled:
            pts = centre[..., None, :] + self.aux_init.view(4, 2) * wh[..., None, :] * 0.5      # 4 distinct starts
        outs = []
        ped = (family == 2)[..., None]
        for k, layer in enumerate(self.layers):
            ref = to_norm(centre)
            q = layer(q, self.pos(sine_embed(ref)), ref, scale, values, pad_mask)
            r = self.h_centre[k](q)
            if coupled:
                cq = q[:, :, None, :].expand(-1, -1, 4, -1) + self.corner_emb
                pref = to_norm(pts)
                cq = self.corner_layers[k](cq, self.pos(sine_embed(pref)), pref, scale, values)
                pts = pts.detach() + self.h_point[k](cq) * wh[..., None, :] * 0.5
                veh_c = pts.mean(-2) + r * wh * 0.25
                quad = parallelogram_from_points(pts, pts.mean(-2), s)
                quad = quad - quad.mean(-2, keepdim=True) + veh_c[..., None, :]
                pts = quad.detach()                    # the next layer samples at the parallelogram's corners
            else:
                veh_c = centre.detach() + r * wh * 0.5
                sp = self.h_poly[k](q)
                S = torch.complex(sp[..., 0], sp[..., 1])
                P = torch.complex(sp[..., 2], sp[..., 3])
                quad = veh_c[..., None, :] + torch.view_as_real(poly_roots(S, P)) * s[..., None, None]
            ped_c = bottom + torch.tanh(r) * wh * PED_RES
            centre = torch.where(ped, ped_c, veh_c)
            head_pt = bottom + (self.h_aux[k](q)[..., :2] + const((0.0, -1.8), q.device)) * wh * 0.5
            aux = torch.where(ped[..., None], head_pt[..., None, :].expand_as(quad), quad)
            c = self.h_cov[k](q)
            Lc = torch.zeros(*q.shape[:2], 2, 2, device=q.device)
            Lc[..., 0, 0] = c[..., 0].clamp(-8, 3).exp()
            Lc[..., 1, 0] = c[..., 1]
            Lc[..., 1, 1] = c[..., 2].clamp(-8, 3).exp()
            outs.append(dict(centre=centre, aux=aux, cov_L=Lc, valid=self.h_valid[k](q)[..., 0]))
            centre = centre.detach()
        return outs


def cyclic(quad):
    """Corners (..., 4, 2) of an unordered set put in cyclic order (by angle about their mean)."""
    d = quad - quad.mean(-2, keepdims=True)
    order = np.argsort(np.arctan2(d[..., 1], d[..., 0]), axis=-1)
    return np.take_along_axis(quad, order[..., None], axis=-2)


def build_head(args):
    """The head from a checkpoint's (or the training config's) arguments."""
    in_ch = tuple(args["in_ch"])
    CandidateHead.STRIDE = 4 if args.get("p2") else 8
    return FootprintHead(in_ch=in_ch, adapters=args.get("adapters", True), corner_mode=args.get("corner_mode", "coupled"),
                         p2=args.get("p2", False), anchor=args.get("anchor_head", False))


def load_model(ckpt, weights_dir, device="cuda"):
    """(head in eval mode, image network, checkpoint args) of a checkpoint, for evaluation."""
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    a = ck["args"]
    head = build_head(a).to(device).eval()
    head.load_state_dict(ck["head"])
    net = load_backbone(ck, weights_dir, device)
    return head, net, a
