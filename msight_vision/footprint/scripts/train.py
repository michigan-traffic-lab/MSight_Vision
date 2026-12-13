"""Train the footprint detector.

Per step: a batch of random upright views (data.FootprintViews) goes through the image network; the head's features
give the heatmap (dense_losses) and the anchor head (anchor_loss); the heatmap's peaks (+ a query at every label no
peak is near) are the decoder's queries, matched one-to-one to the labels (targets.build_batch); the decoder's
outputs get decoder_losses. After every epoch: a short validation (val_images images x 7 views) and the checkpoint
<out>/last.pt (head weights, tuned YOLO weights, optimizer and schedule state, and the arguments, which define the
network: build_head / load_backbone read them back).

usage: python -m msight_vision.footprint.scripts.train --config configs/anchor_c.yaml --data <training set dir> --out runs/<name>
       [--resume runs/<name>/last.pt] [--init <checkpoint>] [--smoke-steps 5] [any config key as --key value]
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from msight_vision.footprint.data import FootprintViews, collate, load_excluded, load_index, val_ids
from msight_vision.footprint.geometry import ground_of_view_px
from msight_vision.footprint.losses import AnchorLoss, decoder_losses, dense_losses
from msight_vision.footprint.model import RfDetrBackbone, TunableYOLO, build_head
from msight_vision.footprint.targets import build_batch, heat_queries, run_views

H_NORM = 9.0


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML file with defaults for the options below (configs/anchor_c.yaml)")
    ap.add_argument("--data", required=True, help="training set: index.jsonl, cameras.json, images/, ignore/, roi/, "
                    "val_ids.json, exclude.txt (README 'Dataset')")
    ap.add_argument("--out", required=True, help="run folder (last.pt, log.jsonl, split.json)")
    ap.add_argument("--weights", default="models/yolo26x.pt", help="base YOLO26 / YOLO11 / RT-DETR weights")
    ap.add_argument("--family", default="yolo", choices=["yolo", "rfdetr"],
                    help="image network: an ultralytics model (YOLO or RT-DETR, from --weights) or RF-DETR-M's encoder")
    ap.add_argument("--teacher", default=None, help="--family rfdetr: frozen YOLO whose boxes supervise the box codes")
    ap.add_argument("--tune-neck", type=int, default=1, help="fine-tune YOLO layers from this index (>= 1)")
    ap.add_argument("--tune-lr-scale", type=float, default=0.1, help="YOLO learning rate = this x --lr")
    ap.add_argument("--p2", action=argparse.BooleanOptionalAction, default=True, help="stride-4 level")
    ap.add_argument("--view-width", type=int, default=640)
    ap.add_argument("--corner-mode", default="coupled", choices=["coupled", "poly"])
    ap.add_argument("--adapters", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--anchor-head", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--anchor-w", type=float, default=0.25)
    ap.add_argument("--peaks", type=int, default=60, help="heatmap peaks (queries) per view")
    ap.add_argument("--far-weight", type=float, default=25.0, help="D0 (m) of the distance weight; 0 = off")
    ap.add_argument("--nll-from", type=int, default=2, help="covariance NLL from this epoch on")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation steps")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-images", type=int, default=300, help="validation images per epoch (x 7 views); 0 = none")
    ap.add_argument("--init", help="start from this checkpoint's head and tuned YOLO weights (fine-tuning)")
    ap.add_argument("--resume", help="continue this run's last.pt; a larger --epochs extends it (the cosine "
                    "schedule is recomputed over the new length)")
    ap.add_argument("--save-epochs", default="", help="also keep last_e<epoch>.pt for these epochs (comma separated)")
    ap.add_argument("--holdout", help="JSON list of training ids held out of training (the paper's dev split); they "
                    "are the per-epoch validation images, and every epoch's weights are kept (e<epoch>.pt, no optimizer)")
    ap.add_argument("--smoke-steps", type=int, default=0, help="stop every epoch after this many steps (smoke test)")
    ap.add_argument("--log-every", type=int, default=100)
    pre, _ = ap.parse_known_args()
    if pre.config:
        cfg = yaml.safe_load(Path(pre.config).read_text()) or {}
        known = {a.dest for a in ap._actions}
        bad = sorted(set(cfg) - known)
        if bad:
            raise SystemExit(f"{pre.config}: unknown keys {bad}")
        ap.set_defaults(**cfg)
    args = ap.parse_args()
    assert args.tune_neck >= 1, "--tune-neck must be >= 1 (layer 0 is the stem; the head needs a tuned network)"
    return args


@torch.no_grad()
def validate(head, net, loader, peaks):
    """Quick per-epoch check on the deployed views: recall / precision at valid 0.5 (per view), median contact-point
    error of the matched queries in view px and in m (9 m pole)."""
    head.eval()
    n_gt, tp, fp, err_px, err_m = 0, 0, 0, [], []
    for samples in loader:
        batch, o = run_views(head, net, samples, peaks)
        vp = torch.sigmoid(o["valid"]).cpu().numpy()
        t_idx, v_w = batch["t_idx"].numpy(), batch["v_w"].cpu().numpy()
        for b, s in enumerate(samples):
            n_gt += len(s["family"])
            m = t_idx[b] >= 0
            tp += int((m & (vp[b] >= 0.5)).sum())
            fp += int((~m & (v_w[b] > 0) & (vp[b] >= 0.5)).sum())
            for q in np.flatnonzero(m):
                c_p = o["centre"][b, q].cpu().numpy().astype(np.float64)
                c_t = s["centre"][t_idx[b, q]].astype(np.float64)
                err_px.append(np.linalg.norm(c_p - c_t))
                g = ground_of_view_px(s["M"].astype(np.float64), np.stack([c_p, c_t]))
                err_m.append(np.linalg.norm(g[0] - g[1]) * H_NORM)
    head.train()
    return dict(labels=n_gt, recall_valid50=round(tp / max(n_gt, 1), 4), precision_valid50=round(tp / max(tp + fp, 1), 4),
                centre_px_median=round(float(np.median(err_px)), 3) if err_px else None,
                centre_m_median=round(float(np.median(err_m)), 3) if err_m else None)


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    if os.environ.get("GPU_MEM_FRAC"):     # 8 GB card under Windows: fail instead of spilling into shared memory
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GPU_MEM_FRAC"]))
    rows = load_index(args.data)
    cams = json.loads((Path(args.data) / "cameras.json").read_text())["cameras"]
    missing = sorted({f"{r['camera']}@{r['w']}x{r['h']}" for r in rows} - set(cams))
    assert not missing, f"cameras.json lacks {missing[:5]} (run scripts.fit_intrinsics)"
    vids = val_ids(args.data, rows)
    tr = [r for r in rows if r["id"] not in vids]
    va_all = [r for r in rows if r["id"] in vids]
    excl = load_excluded(args.data)                 # after the split, so the validation clips do not move
    tr = [r for r in tr if r["id"] not in excl]
    if args.holdout:
        hold = set(json.loads(Path(args.holdout).read_text()))
        va_all = [r for r in tr if r["id"] in hold]
        tr = [r for r in tr if r["id"] not in hold]
    rng = np.random.default_rng(0)
    va = [va_all[i] for i in sorted(rng.choice(len(va_all), min(args.val_images, len(va_all)), replace=False))]
    (out / "split.json").write_text(json.dumps(dict(n_train=len(tr), n_val_images=len(va),
                                                    val_ids=sorted(r["id"] for r in va_all)), indent=1))
    ds_tr = FootprintViews(args.data, tr, cams, train=True, view_w=args.view_width)
    ds_va = FootprintViews(args.data, va, cams, train=False, view_w=args.view_width)
    kw = dict(num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0)
    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, **kw)

    if args.family == "rfdetr":
        assert args.p2 and args.teacher, "rfdetr: P2-P5 only, and a --teacher YOLO for the box codes"
        net = RfDetrBackbone(dev, teacher=args.teacher, imgsz=args.view_width)
    else:
        net = TunableYOLO(args.weights, dev, imgsz=args.view_width, neck_from=args.tune_neck, p2=args.p2)
    extra = net.extra_parameters() if hasattr(net, "extra_parameters") else []   # new layers: head learning rate
    digest0 = net.weights_digest()
    args.in_ch = net.feature_channels()                          # recorded in the checkpoint's args
    head = build_head(vars(args)).to(dev)
    anchor_loss = AnchorLoss(head.anchor) if args.anchor_head else None
    if args.init:      # the head and the tuned YOLO weights of an earlier model (missing parts stay new)
        ck_i = torch.load(args.init, map_location=dev, weights_only=False)
        miss, unexp = head.load_state_dict(ck_i["head"], strict=False)
        net.tune.load_state_dict(ck_i["yolo_tuned"], strict=False)
        print(f"init from {args.init}: {len(miss)} new tensors, {len(unexp)} unused", flush=True)
    elif args.anchor_head and not args.resume and hasattr(net, "tune"):
        print("anchor head from the pretrained Detect: %d / %d tensors" % head.anchor.init_from(net.tune.model[-1]),
              flush=True)
    opt = torch.optim.AdamW([dict(params=list(head.parameters()) + extra, lr=args.lr),
                             dict(params=net.parameters(), lr=args.lr * args.tune_lr_scale)], lr=args.lr, weight_decay=1e-4)
    steps = max(1, args.epochs * len(dl_tr) // args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    ep0 = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        head.load_state_dict(ck["head"])
        net.tune.load_state_dict(ck["yolo_tuned"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        ep0 = ck["epoch"] + 1
    print(f"train {len(tr)} images, val {len(va)} images x 7 views; head {sum(p.numel() for p in head.parameters()) / 1e6:.2f} M "
          f"params, YOLO tuned {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M; {len(dl_tr)} steps/epoch", flush=True)
    log = open(out / "log.jsonl", "a")
    params = list(head.parameters()) + net.parameters() + extra
    head.train()
    for ep in range(ep0, args.epochs):
        w_nll = 0.0 if ep < args.nll_from else min(1.0, (ep - args.nll_from + 1) / 2)
        t0, acc, skipped, n_acc = time.time(), {}, 0, 0
        for it, samples in enumerate(dl_tr):
            if args.smoke_steps and it >= args.smoke_steps:
                break
            dets, feats, pad_top, inp_hw = net([s["image"] for s in samples])
            values = head.features(feats)
            heat, breg = head.cand(values[0])
            l_heat, l_box = dense_losses(heat, breg, samples, build_batch(samples, dets, dev), pad_top)
            loss = l_heat + l_box
            lg = dict(heat=float(l_heat.detach()), box=float(l_box.detach()))
            if anchor_loss is not None:
                l_anc, items = anchor_loss(head.anchor_preds, samples, pad_top, inp_hw)
                loss = loss + args.anchor_w * l_anc
                lg.update(anchor=float(l_anc.detach()), **{"anc_" + k: v for k, v in items.items()})
            queries = heat_queries(samples, heat, breg, pad_top, args.peaks, train=True)
            batch = build_batch(samples, queries, dev, jitter=np.random.random() < 0.5)
            outs = head(feats, pad_top, inp_hw, batch["boxes"], batch["family"], batch["score"], batch["M"],
                        (samples[0]["image"].shape[1], samples[0]["image"].shape[0]), batch["pad"], values=values)
            l_dec, lg_dec = decoder_losses(outs, batch, samples, w_nll, args.far_weight)
            loss = loss + l_dec
            lg.update(lg_dec)
            if torch.isfinite(loss):
                (loss / args.accum).backward()
            else:                                   # a non-finite loss must not reach the weights
                skipped += 1
            if (it + 1) % args.accum == 0:
                gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if torch.isfinite(gn):
                    opt.step()
                else:
                    skipped += 1
                sched.step()
                opt.zero_grad(set_to_none=True)
            for k, v in lg.items():
                acc[k] = acc.get(k, 0) + v
            n_acc += 1
            if (it + 1) % args.log_every == 0 or (args.smoke_steps and it + 1 == args.smoke_steps):
                msg = {k: round(v / n_acc, 4) for k, v in acc.items()}
                print(f"ep {ep} it {it + 1}/{len(dl_tr)} {(time.time() - t0) / (it + 1):.2f} s/it "
                      f"lr {sched.get_last_lr()[0]:.2e} {msg}" + (f" skipped {skipped}" if skipped else ""), flush=True)
                log.write(json.dumps(dict(ep=ep, it=it + 1, **msg)) + "\n")
                log.flush()
                acc, n_acc = {}, 0
        if len(va):
            summ = validate(head, net, dl_va, args.peaks)
            print(f"== epoch {ep} done in {(time.time() - t0) / 60:.1f} min; val {summ}", flush=True)
            log.write(json.dumps(dict(ep=ep, val=summ)) + "\n")
            log.flush()
        print(f"== epoch {ep} saved ({(time.time() - t0) / 60:.1f} min)", flush=True)
        # heat_only / v2 are recorded for compatibility with the research code's checkpoint readers
        saved_args = dict(vars(args), heat_only=True, v2=True)
        torch.save(dict(head=head.state_dict(), yolo_tuned=net.tuned_state(), opt=opt.state_dict(),
                        sched=sched.state_dict(), epoch=ep, args=saved_args), out / "last.pt.tmp")
        os.replace(out / "last.pt.tmp", out / "last.pt")      # atomic: a crash mid-save never leaves a broken last.pt
        if args.holdout:
            torch.save(dict(head=head.state_dict(), yolo_tuned=net.tuned_state(), epoch=ep, args=saved_args),
                       out / f"e{ep}.pt")
        if str(ep) in args.save_epochs.split(","):
            import shutil
            shutil.copy(out / "last.pt", out / f"last_e{ep}.pt")
    assert net.weights_digest() == digest0, "the frozen YOLO's weights changed"


if __name__ == "__main__":
    main()
