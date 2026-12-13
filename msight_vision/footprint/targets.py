"""Queries and their targets: heatmap peaks -> query boxes, and the one-to-one match of queries to labels.

Used by training (train.py, losses.py) and by the evaluations (eval_val.py, eval_common.py), so both see exactly the
same queries and the same notion of "matched".
"""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .data import IGN_DS, MAX_GROUND
from .geometry import ground_of_view_px
from .model import ANCHOR_UP, CandidateHead

MAX_Q = 120               # queries per view at most


def match(boxes, fam, tgt):
    """One-to-one match of query boxes to the labels of one view -> (query indices, label indices).

    Cost: distance from the label's contact point to the query's start point (box bottom centre raised by ANCHOR_UP),
    in box sizes; pedestrians add the head-to-box-top distance. A pair is allowed when the families agree, the label's
    point lies in the box enlarged by 15 %, the cost is < 0.9, and the label fits the box (a footprint spans 0.4 - 1.3
    box widths and sits in the box's lower part; a pedestrian's feet-head line is 0.5 - 1.4 box heights): pairs that
    fail are another road user's label."""
    if not len(boxes) or not len(tgt["family"]):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    x0, y0, x1, y1 = boxes.T
    w, h = np.maximum(x1 - x0, 2), np.maximum(y1 - y0, 2)
    anchor = np.c_[(x0 + x1) / 2, y1 - ANCHOR_UP.numpy()[fam] * h]
    c = tgt["centre"]
    cost = np.linalg.norm(c[None] - anchor[:, None], axis=-1) / np.sqrt(w * h)[:, None]
    ped = tgt["family"] == 2
    if ped.any():
        head = tgt["aux"][:, 0]
        cost[:, ped] += np.linalg.norm(head[None, ped] - np.c_[(x0 + x1) / 2, y0][:, None], axis=-1) / h[:, None]
    inside = ((c[None, :, 0] >= (x0 - 0.15 * w)[:, None]) & (c[None, :, 0] <= (x1 + 0.15 * w)[:, None])
              & (c[None, :, 1] >= (y0 - 0.15 * h)[:, None]) & (c[None, :, 1] <= (y1 + 0.15 * h)[:, None]))
    ok = inside & (fam[:, None] == tgt["family"][None]) & (cost < 0.9)
    a = tgt["aux"]
    qw = a[:, :, 0].max(1) - a[:, :, 0].min(1)
    hf = np.linalg.norm(a[:, 0] - c, axis=1)
    veh = tgt["family"] != 2
    fit_veh = (qw[None] <= 1.3 * w[:, None]) & (qw[None] >= 0.4 * w[:, None]) & (c[None, :, 1] >= (y0 + 0.25 * h)[:, None])
    fit_ped = (hf[None] >= 0.5 * h[:, None]) & (hf[None] <= 1.4 * h[:, None])
    ok &= np.where(veh[None], fit_veh, fit_ped)
    cost = np.where(ok, cost, 1e6)
    r, k = linear_sum_assignment(cost)
    keep = cost[r, k] < 1e6
    return r[keep].astype(np.int64), k[keep].astype(np.int64)


def build_batch(samples, dets, device, jitter=False):
    """Pad the queries of a batch of views to (B, N) tensors and attach their targets.

    dets per view: (boxes, family, score) and optionally a 4th array marking heatmap proposals ("candidates").
    Non-candidate boxes (the frozen YOLO's, used only to supervise the box codes) are matched first; candidates only
    to the labels they left. jitter: N(0, 0.03) box-size noise on the boxes (training).
    Returns boxes, family, score, pad (True = padding), t_idx (matched label index or -1), v_w (weight of the valid
    loss: 0 where an unmatched query cannot count as a false positive, i.e. in the ignore mask or beyond
    0.9 MAX_GROUND), M, is_cand."""
    B = len(samples)
    N = max(1, min(MAX_Q, max(len(d[0]) for d in dets)))
    boxes = torch.zeros(B, N, 4)
    fam = torch.zeros(B, N, dtype=torch.long)
    score = torch.zeros(B, N)
    pad = torch.ones(B, N, dtype=torch.bool)
    is_cand = torch.zeros(B, N, dtype=torch.bool)
    t_idx = torch.full((B, N), -1, dtype=torch.long)
    v_w = torch.zeros(B, N)
    for b, (s, d) in enumerate(zip(samples, dets)):
        bx, fm, sc = d[:3]
        cand = d[3] if len(d) > 3 else np.zeros(len(bx), bool)
        order = np.r_[np.flatnonzero(~cand)[np.argsort(-sc[~cand])], np.flatnonzero(cand)[np.argsort(-sc[cand])]][:N]
        bx, fm, sc, cand = bx[order], fm[order], sc[order], cand[order]
        if jitter and len(bx):
            w, h = bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]
            bx = bx + np.random.normal(0, 0.03, bx.shape).astype(np.float32) * np.c_[w, h, w, h]
        n = len(bx)
        boxes[b, :n] = torch.from_numpy(bx)
        fam[b, :n] = torch.from_numpy(fm)
        score[b, :n] = torch.from_numpy(sc)
        pad[b, :n] = False
        is_cand[b, :n] = torch.from_numpy(cand)
        y = np.flatnonzero(~cand)
        di, ti = match(bx[y], fm[y], s)
        di = y[di]
        c = np.flatnonzero(cand)
        if len(c) and len(s["family"]):
            left = np.setdiff1d(np.arange(len(s["family"])), ti)
            sub = dict(family=s["family"][left], centre=s["centre"][left], aux=s["aux"][left])
            dc, tc = match(bx[c], fm[c], sub)
            di, ti = np.r_[di, c[dc]], np.r_[ti, left[tc]]
        t_idx[b, torch.from_numpy(di.astype(np.int64))] = torch.from_numpy(ti.astype(np.int64))
        if n:                     # where may an unmatched query count as a false positive?
            anchor = np.c_[(bx[:, 0] + bx[:, 2]) / 2, bx[:, 3] - ANCHOR_UP.numpy()[fm] * (bx[:, 3] - bx[:, 1])]
            g = np.linalg.norm(ground_of_view_px(s["M"].astype(np.float64), anchor.astype(np.float64)), axis=-1)
            iy = np.clip((anchor[:, 1] // IGN_DS).astype(int), 0, s["ignore"].shape[0] - 1)
            ix = np.clip((anchor[:, 0] // IGN_DS).astype(int), 0, s["ignore"].shape[1] - 1)
            trusted = (s["ignore"][iy, ix] == 0) & (g < MAX_GROUND * 0.9) & np.isfinite(g)
            wv = trusted.astype(np.float32)
            wv[di] = 1.0
            v_w[b, :n] = torch.from_numpy(wv)
    M = torch.from_numpy(np.stack([s["M"] for s in samples]))
    return dict(boxes=boxes.to(device), family=fam.to(device), score=score.to(device), pad=pad.to(device),
                t_idx=t_idx, v_w=v_w.to(device), M=M.to(device), is_cand=is_cand)


def heat_queries(samples, heat, breg, pad_top, peaks=60, train=True):
    """The decoder's queries: the heatmap's top `peaks` local maxima per view (score = peak probability). In training,
    every label no peak is near (within 1.5 cells) also gets a query at its (jittered) contact point with the box
    code there and score 0.5, so the decoder learns on every road user from the first step.
    Returns per view (boxes, family, score, is_candidate = all True)."""
    S = CandidateHead.STRIDE
    props = CandidateHead.peaks(heat.detach(), breg.detach(), pad_top, k=peaks)
    out = []
    H, W = heat.shape[-2:]
    for b, (s, (pb, pf, ps, puv)) in enumerate(zip(samples, props)):
        extra_b, extra_f = [], []
        if train and len(s["family"]):
            near = ((np.linalg.norm(s["centre"][:, None] - puv[None], axis=-1) < 1.5 * S).any(1) if len(puv)
                    else np.zeros(len(s["family"]), bool))
            for kk in np.flatnonzero(~near):
                c = s["centre"][kk] + np.random.normal(0, 3.0, 2)
                cx, cy = int(c[0] / S), int((c[1] + pad_top) / S)
                if 0 <= cx < W and 0 <= cy < H:
                    code = breg[b, :, cy, cx].detach()
                    uv = torch.tensor(c, dtype=torch.float32, device=code.device)
                    extra_b.append(CandidateHead.decode_box(uv, code).cpu().numpy())
                    extra_f.append(int(s["family"][kk]))
        eb = np.array(extra_b, np.float32).reshape(-1, 4)
        cb = np.r_[pb, eb].astype(np.float32)
        cf = np.r_[pf, np.array(extra_f, np.int64)].astype(np.int64)
        cs = np.r_[ps, np.full(len(eb), 0.5, np.float32)].astype(np.float32)
        out.append((cb, cf, cs, np.ones(len(cb), bool)))
    return out


@torch.no_grad()
def run_views(head, net, samples, peaks):
    """Evaluation forward pass on a batch of view samples: queries from the heatmap, matched to the labels.
    Returns (batch, last-layer outputs)."""
    _, feats, pad_top, inp_hw = net([s["image"] for s in samples])
    values = head.features(feats)
    heat, breg = head.cand(values[0])
    dets = heat_queries(samples, heat, breg, pad_top, peaks, train=False)
    batch = build_batch(samples, dets, "cuda")
    img_wh = (samples[0]["image"].shape[1], samples[0]["image"].shape[0])
    o = head(feats, pad_top, inp_hw, batch["boxes"], batch["family"], batch["score"], batch["M"], img_wh,
             batch["pad"], values=values)[-1]
    return batch, o
