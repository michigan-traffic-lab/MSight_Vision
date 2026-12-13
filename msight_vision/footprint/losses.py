"""Training losses.

dense_losses   CenterNet focal loss on the contact-point heatmap (all labels), and the box code (smooth L1) at the
               labels the frozen YOLO boxed (its box is the target: it defines what a query box looks like).
anchor_loss    ultralytics' TAL assignment + BCE / CIoU / DFL loss of the anchor head on the labels' axis-aligned boxes.
decoder_losses per decoder layer, on the matched queries (targets.build_batch):
  centre       smooth L1 of the contact point, in view px / box size (near and far count alike), weighted by
               1 / (1 + (d / far_weight_m)^2) with d the label's ground distance (far labels are the least exact)
  corners      L1 of the 4 corners in px / box size, the best of the 8 cyclic orders (labels start at an arbitrary
               corner and run either way), same distance weight; vehicles and two-wheelers
  head         L1 of a pedestrian's head in px / box height
  valid        BCE "matched to a label"; unmatched queries count as negatives only where labels are trusted
  nll          Gaussian NLL of the contact point on the normalized ground under the predicted covariance, on the
               last layer, from epoch nll_from on (ramped in over 2 epochs)
  layer loss = centre + 0.5 corners + 0.2 head + 0.5 valid (+ 0.1 nll); earlier layers count half.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .data import IGN_DS
from .geometry import ground_of_view_px
from .model import CandidateHead

H_NORM = 9.0              # metres per normalized ground unit (a typical pole), for the far weight
PED_BOX_W = 0.4           # anchor head: a pedestrian's box is this wide (times its feet-head length)
ORDERS = [np.roll(np.arange(4), s) for s in range(4)] + [np.roll(np.arange(4)[::-1], s) for s in range(4)]


def dense_losses(heat, breg, samples, batch, pad_top):
    """heat (B, 3, H, W), breg (B, 4, H, W) on the letterboxed view's grid (pad_top rows above the view). Peaks are
    Gaussians with sigma = 0.15 of the object's extent in cells (at least 0.8); cells in the ignore mask get no
    negative loss. batch: build_batch on the frozen YOLO's boxes (its matched boxes are the box-code targets)."""
    S = CandidateHead.STRIDE
    B, C, H, W = heat.shape
    tgt = np.zeros((B, C, H, W), np.float32)
    wgt = np.ones((B, 1, H, W), np.float32)
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    box_cells, box_tgts = [], []
    for b, s in enumerate(samples):
        ign = s["ignore"]
        iy = np.clip(((np.arange(H) * S + S / 2 - pad_top) // IGN_DS).astype(int), 0, ign.shape[0] - 1)
        ix = np.clip(((np.arange(W) * S + S / 2) // IGN_DS).astype(int), 0, ign.shape[1] - 1)
        wgt[b, 0] = 1.0 - ign[iy][:, ix]
        for f, c, a in zip(s["family"], s["centre"], s["aux"]):
            cx, cy = c[0] / S, (c[1] + pad_top) / S
            if not (0 <= cx < W and 0 <= cy < H):
                continue
            ext = np.linalg.norm(a[0] - c) * 2 if f == 2 else max(np.ptp(a[:, 0]), np.ptp(a[:, 1]))
            sig = max(0.8, 0.15 * ext / S)
            g = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * sig * sig))
            tgt[b, f] = np.maximum(tgt[b, f], g)
            tgt[b, f, int(cy), int(cx)] = 1.0
            wgt[b, 0, int(cy), int(cx)] = 1.0
        t_idx = batch["t_idx"][b].numpy()
        for q in np.flatnonzero((t_idx >= 0) & ~batch["is_cand"][b].numpy()):
            c = s["centre"][t_idx[q]]
            x0, y0, x1, y1 = batch["boxes"][b, q].tolist()
            w, h = max(x1 - x0, 2.0), max(y1 - y0, 2.0)
            cx, cy = int(c[0] / S), int((c[1] + pad_top) / S)
            if 0 <= cx < W and 0 <= cy < H:
                box_cells.append((b, cy, cx))
                box_tgts.append([np.log(w / S), np.log(h / S), ((x0 + x1) / 2 - c[0]) / w, ((y0 + y1) / 2 - c[1]) / h])
    t = torch.from_numpy(tgt).to(heat.device)
    w = torch.from_numpy(wgt).to(heat.device)
    p = torch.sigmoid(heat).clamp(1e-4, 1 - 1e-4)
    pos = (t == 1).float()
    l_pos = -(pos * (1 - p) ** 2 * p.log()).sum()
    l_neg = -((1 - pos) * (1 - t) ** 4 * p ** 2 * (1 - p).log() * w).sum()
    l_heat = (l_pos + l_neg) / pos.sum().clamp_min(1)
    if box_cells:
        bi = torch.tensor(box_cells, device=heat.device)
        pred = breg[bi[:, 0], :, bi[:, 1], bi[:, 2]]
        l_box = F.smooth_l1_loss(pred, torch.tensor(box_tgts, device=heat.device, dtype=torch.float32), beta=0.1)
    else:
        l_box = breg.sum() * 0
    return l_heat, l_box


class AnchorLoss:
    """ultralytics' v8DetectionLoss around the anchor head's Detect (default gains box 7.5, cls 0.5, dfl 1.5)."""

    def __init__(self, anchor_head):
        from types import SimpleNamespace
        from ultralytics.utils.loss import v8DetectionLoss
        wrap = torch.nn.Module()
        wrap.model = torch.nn.ModuleList([anchor_head.det])
        wrap.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
        self.loss = v8DetectionLoss(wrap)

    @staticmethod
    def targets(samples, pad_top, inp_hw):
        """The labels as ultralytics targets on the letterboxed view {batch_idx, cls, bboxes (xywh, normalized)}:
        vehicles / two-wheelers the footprint's axis-aligned box, pedestrians the feet-head segment widened to
        PED_BOX_W of its length."""
        Hin, Win = (float(v) for v in inp_hw)
        bi, cl, bb = [], [], []
        for b, s in enumerate(samples):
            H, W = s["image"].shape[:2]
            for f, c, a in zip(s["family"], s["centre"], s["aux"]):
                if f == 2:
                    pts = np.stack([c, a[0]])
                    h = np.linalg.norm(a[0] - c)
                    lo, hi = pts.min(0) - [PED_BOX_W * h / 2, 0.05 * h], pts.max(0) + [PED_BOX_W * h / 2, 0.05 * h]
                else:
                    lo, hi = a.min(0), a.max(0)
                lo, hi = np.maximum(lo, 0), np.minimum(hi, [W, H])
                if (hi - lo).min() < 2:
                    continue
                bi.append(b)
                cl.append(int(f))
                bb.append([(lo[0] + hi[0]) / 2 / Win, ((lo[1] + hi[1]) / 2 + pad_top) / Hin,
                           (hi[0] - lo[0]) / Win, (hi[1] - lo[1]) / Hin])
        return dict(batch_idx=torch.tensor(bi, dtype=torch.float32), cls=torch.tensor(cl, dtype=torch.float32),
                    bboxes=torch.tensor(bb, dtype=torch.float32).reshape(-1, 4))

    def __call__(self, preds, samples, pad_top, inp_hw):
        """Loss per image. Anchors inside a sample's ignore mask are taken out of the class loss (their logits
        replaced by a constant far below zero, detached), as the heat loss does."""
        from ultralytics.utils.tal import make_anchors
        pts, _ = make_anchors(preds["feats"], self.loss.stride, 0.5)
        strides = torch.cat([torch.full((f.shape[2] * f.shape[3],), float(s))
                             for f, s in zip(preds["feats"], self.loss.stride)])
        xy = (pts.cpu() * strides[:, None]).numpy()
        ign = np.zeros((len(samples), len(xy)), bool)
        for b, s in enumerate(samples):
            m = s["ignore"]
            iy = ((xy[:, 1] - pad_top) // IGN_DS).astype(int)
            ix = (xy[:, 0] // IGN_DS).astype(int)
            ok = (iy >= 0) & (iy < m.shape[0]) & (ix >= 0) & (ix < m.shape[1])
            ign[b, ok] = m[iy[ok], ix[ok]] > 0.5
        ig = torch.from_numpy(ign).to(preds["scores"].device)[:, None, :]
        preds = dict(preds, scores=torch.where(ig, torch.full_like(preds["scores"], -20.0).detach(), preds["scores"]))
        loss, items = self.loss(preds, self.targets(samples, pad_top, inp_hw))
        return loss.sum() / len(samples), {k: float(v) for k, v in items.items()}


def decoder_losses(outs, batch, samples, w_nll, far_weight_m=25.0):
    """outs: the head's per-layer outputs; batch: build_batch on the queries. Returns (loss, log dict)."""
    dev = batch["boxes"].device
    M = batch["M"]
    b_i, q_i = torch.nonzero(batch["t_idx"] >= 0, as_tuple=True)
    t = batch["t_idx"][b_i, q_i]
    n = len(t)
    tc = (torch.stack([torch.from_numpy(samples[b]["centre"][k]) for b, k in zip(b_i.tolist(), t.tolist())]).to(dev)
          if n else torch.zeros(0, 2, device=dev))
    ta = (torch.stack([torch.from_numpy(samples[b]["aux"][k]) for b, k in zip(b_i.tolist(), t.tolist())]).to(dev)
          if n else torch.zeros(0, 4, 2, device=dev))
    tf = batch["family"][b_i, q_i]
    Mb = M[b_i]
    g_t = ground_of_view_px(Mb, tc[:, None])[:, 0]
    h_box = (batch["boxes"][b_i, q_i, 3] - batch["boxes"][b_i, q_i, 1]).clamp_min(4)
    is_ped = tf == 2
    veh = ~is_ped
    valid_t = torch.zeros_like(batch["v_w"])
    valid_t[b_i, q_i] = 1.0
    bx_m = batch["boxes"][b_i, q_i]
    s_box = ((bx_m[:, 2] - bx_m[:, 0]).clamp_min(4) * (bx_m[:, 3] - bx_m[:, 1]).clamp_min(4)).sqrt()
    w_far = (1.0 / (1.0 + (g_t.norm(dim=-1) * H_NORM / far_weight_m) ** 2)) if far_weight_m > 0 \
        else torch.ones(n, device=dev)

    def wmean(x, w):
        return (x * w).sum() / w.sum().clamp_min(1e-6)

    total, logs = 0.0, {}
    for k, o in enumerate(outs):
        last = k == len(outs) - 1
        pc = o["centre"][b_i, q_i]
        e_c = (pc - tc) / s_box[:, None]
        l_c = F.smooth_l1_loss(e_c, torch.zeros_like(e_c), beta=0.02, reduction="none").sum(-1).clamp(max=1.0)
        l_c = wmean(l_c, w_far) if n else pc.sum() * 0
        pa = o["aux"][b_i, q_i]
        if veh.any():
            A_p, A_t = pa[veh] / s_box[veh, None, None], ta[veh] / s_box[veh, None, None]
            cands = torch.stack([(A_p[:, idx] - A_t).abs().sum((-1, -2)) for idx in ORDERS], -1)
            l_a = wmean(cands.min(-1)[0].clamp(max=2.0), w_far[veh]) / 4
        else:
            l_a = pa.sum() * 0
        if is_ped.any():
            l_h = ((pa[is_ped, 0] - ta[is_ped, 0]).abs().sum(-1) / h_box[is_ped]).clamp(max=2.0).mean()
        else:
            l_h = pa.sum() * 0
        l_v = (F.binary_cross_entropy_with_logits(o["valid"], valid_t, reduction="none") * batch["v_w"]).sum() \
            / batch["v_w"].sum().clamp_min(1)
        layer = l_c + 0.5 * l_a + 0.2 * l_h + 0.5 * l_v
        if last and w_nll > 0 and n:
            g_p = ground_of_view_px(Mb, pc[:, None])[:, 0]
            L = o["cov_L"][b_i, q_i]
            z = torch.linalg.solve_triangular(L, (g_p - g_t)[..., None], upper=False)[..., 0]
            nll = (0.5 * (z ** 2).sum(-1) + L[:, 0, 0].log() + L[:, 1, 1].log()).clamp(max=50).mean()
            layer = layer + w_nll * 0.1 * nll
            logs["nll"] = float(nll.detach())
        total = total + (1.0 if last else 0.5) * layer
        if last:
            logs.update(centre=float(l_c.detach()), corners=float(l_a.detach()), head=float(l_h.detach()),
                        valid=float(l_v.detach()), n_pos=n)
    return total, logs
