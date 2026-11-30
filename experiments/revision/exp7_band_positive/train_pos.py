"""实验 7：把负责检测的格子从框中心挪到曲线上（band 只在训练时用来选正样本）。

检测器 = 实验 1 的 baseline（三层 backbone + CenterNet 头，无注意力）。只改"哪些格子是正样本"：

    --pos center   框中心格（现状；训练与 hbatbox_flipfix_none 逐位相同）
    --pos apex     band 顶点所在格（顶点在图外时取图内弧段的最高点）
    --pos boxtop   框反推的顶点（框上边中点下 th/2）—— apex 的对照
    --pos band     band 中心线经过的所有格
    --pos boxarc   框反推的弧经过的所有格 —— band 的对照
    --pos box      框内所有格 —— band 的对照

正样本格回归框宽高和"框中心相对本格的偏移"（单位：格，不再限制在 ±0.5）。一个目标有 K 个正样本格时每格权重 1/K，
损失按目标数归一化（K = 1 时与原损失相同）。推理时所有 arm 都做框 NMS（IoU 0.5）。
--mode abs 在此基础上加实验 1 的 band 融合（--mask-dir masks_box 即 box-mask 对照），并缓存检测和注意力图给拟合定框用
（eval_fit.py）；--pos center --mode abs 的训练与 hbatbox_flipfix_abs 逐位相同。
数据、顺序、翻转、初始化、轮数与 hbatbox_flipfix_none 相同（--workers 1 时可配对）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp1_basic"))
sys.path.insert(0, str(REV / "shared"))
sys.path.insert(0, str(REV / "exp6_band_read"))
import train_basic as tb  # noqa: E402
from evaluate import evaluate_run  # noqa: E402
from train_read import band_of_boxes, box_curve, curve_y, hbat  # noqa: E402

IMG = 224
S = 8                    # 检测头步长
G = IMG // S             # 28×28
POS = ("center", "apex", "boxtop", "band", "boxarc", "box")
SINGLE = ("center", "apex", "boxtop")
NMS_IOU = 0.5


# ───────────────────────── 正样本位置 ─────────────────────────
def dense_arc(xv, yv, s, w, n=400):
    """中心线在跨度和图内的那一段，(n', 2)。"""
    xs = np.linspace(max(0.0, xv - w), min(float(IMG), xv + w), n)
    ys = np.array([curve_y(x - xv, yv, s) for x in xs])
    ok = (ys >= 0.0) & (ys <= IMG)
    if not ok.any():
        ys, ok = np.clip(ys, 0.0, IMG), np.ones(n, bool)
    return np.stack([xs[ok], ys[ok]], 1)


def arc_of(box, obj, flip, from_band):
    """box 是翻转后的框；obj 是未翻转的标注。from_band=False 或没有 band 参数时用框反推的伪弧。"""
    if from_band and obj is not None:
        p = dense_arc(obj["x_vertex"], obj["y_vertex"], obj["slope"], obj["span"] / 2.0)
        if flip:
            p = p.copy(); p[:, 0] = IMG - p[:, 0]
        return p
    return dense_arc(*box_curve(box))


def cell(v):
    return int(np.clip(round(v / S), 0, G - 1))


def positives(pos, box, obj, flip):
    """单点 arm 返回 [(fx, fy)]（格单位，浮点）；多点 arm 返回去重后的整数格列表。"""
    x1, y1, x2, y2 = box
    if pos == "center":
        bw, bh = x2 - x1, y2 - y1
        return [((x1 + bw / 2.0) / S, (y1 + bh / 2.0) / S)]
    if pos in ("apex", "boxtop"):
        p = arc_of(box, obj, flip, pos == "apex")
        x, y = p[p[:, 1].argmin()]
        return [(x / S, y / S)]
    if pos in ("band", "boxarc"):
        p = arc_of(box, obj, flip, pos == "band")
        return sorted({(cell(x), cell(y)) for x, y in p})
    cells = [(xi, yi) for yi in range(G) for xi in range(G) if x1 <= xi * S <= x2 and y1 <= yi * S <= y2]
    return cells or [(cell((x1 + x2) / 2.0), cell((y1 + y2) / 2.0))]


class PosDataset(tb.PreparedDataset):
    """tb.PreparedDataset，重写热图 / wh / offset / 正样本权重。"""

    def __init__(self, data_dir, phase, pos, annotations, mask_dir="masks_band"):
        super().__init__(data_dir, phase, mask_dir)
        assert (self.input_h, self.input_w) == (IMG, IMG)
        self.pos = pos
        self.objs = {}
        for stem in self.stems:
            g = self.gt[stem]
            assert (g["width"], g["height"]) == (IMG, IMG), (stem, g["width"], g["height"])
            key = g.get("band_key")
            objs = []
            for o in annotations.get(key, []) if key else []:
                o = hbat.normalize_obj(o)
                if hbat.has_band(o):
                    objs.append(hbat.cap_span_to_bottom(o, (IMG, IMG)))
            self.objs[stem] = band_of_boxes(g["boxes"], objs)

    def targets(self, stem, flip):
        """返回 hm, wh, off, weight，以及每个目标拿到的格列表。"""
        hm = np.zeros((G, G), np.float32)
        wh = np.zeros((2, G, G), np.float32)
        off = np.zeros((2, G, G), np.float32)
        weight = np.zeros((G, G), np.float32)
        boxes, cands = [], []
        for box, obj in zip(self.gt[stem]["boxes"], self.objs[stem]):
            x1, y1, x2, y2 = box
            if flip:
                x1, x2 = IMG - x2, IMG - x1
            boxes.append((x1, y1, x2, y2))
            cands.append(positives(self.pos, (x1, y1, x2, y2), obj, flip))
        owner = np.full((G, G), -1)
        if self.pos in SINGLE:
            for i, c in enumerate(cands):
                fx, fy = c[0]
                tb.render_gaussian(hm, fx, fy, tb.HM_SIGMA)
                owner[int(np.clip(round(fy), 0, G - 1)), int(np.clip(round(fx), 0, G - 1))] = i
        else:
            # 一格被多个目标占时归面积小的那个
            area = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
            for i in sorted(range(len(boxes)), key=lambda i: -area[i]):
                for xi, yi in cands[i]:
                    tb.render_gaussian(hm, xi, yi, tb.HM_SIGMA)
                    owner[yi, xi] = i
        cells = []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            ys, xs = np.where(owner == i)
            cells.append(list(zip(xs.tolist(), ys.tolist())))
            if len(ys) == 0:
                continue
            bw, bh = x2 - x1, y2 - y1
            fx, fy = (x1 + bw / 2.0) / S, (y1 + bh / 2.0) / S
            for yi, xi in zip(ys, xs):
                wh[0, yi, xi] = bw / IMG; wh[1, yi, xi] = bh / IMG
                off[0, yi, xi] = fx - xi; off[1, yi, xi] = fy - yi
                weight[yi, xi] = 1.0 / len(ys)
        return hm, wh, off, weight, cells

    def encode(self, idx, flip=False):
        img, _, _, _, _, band, meta = super().encode(idx, flip=flip)
        hm, wh, off, weight, _ = self.targets(self.stems[idx], flip)
        return (img, torch.from_numpy(hm).unsqueeze(0), torch.from_numpy(wh), torch.from_numpy(off),
                torch.from_numpy(weight).unsqueeze(0), band, meta)


# ───────────────────────── 损失与解码 ─────────────────────────
def focal_weighted(logit, hm, weight, alpha=2.0, beta=4.0):
    """tb.focal_loss_heatmap 的带权版：weight ∈ {0, 1} 时完全相同。"""
    pred = torch.sigmoid(logit)
    pos_loss = weight * (1.0 - pred) ** alpha * torch.log(pred.clamp(min=1e-6))
    neg_loss = (1.0 - hm) ** beta * (1.0 - (weight > 0).to(weight.dtype)) * pred ** alpha * torch.log((1.0 - pred).clamp(min=1e-6))
    return -(pos_loss + neg_loss).sum() / weight.sum().clamp(min=1.0)


def nms(dets, thr=NMS_IOU):
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(tb.box_iou(d, k) <= thr for k in keep):
            keep.append(d)
    return keep


@torch.no_grad()
def predict(model, img, max_raw=200):
    hm_logit, wh_p, off_p, _ = model(img.unsqueeze(0).to(tb.device))
    hm = torch.sigmoid(hm_logit[0, 0]).float().cpu().numpy()
    hm = tb._heatmap_nms(hm, 3)
    ys, xs = np.where(hm >= 0.001)
    sc = hm[ys, xs]
    order = np.argsort(-sc, kind="stable")[:max_raw]
    whp, ofp = wh_p[0].float().cpu().numpy(), off_p[0].float().cpu().numpy()
    dets = []
    for yi, xi, s in zip(ys[order], xs[order], sc[order]):
        bw, bh = float(whp[0, yi, xi]) * IMG, float(whp[1, yi, xi]) * IMG
        cx = (xi + float(np.clip(ofp[0, yi, xi], -G, G))) * S
        cy = (yi + float(np.clip(ofp[1, yi, xi], -G, G))) * S
        dets.append([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2, float(s)])
    return dets


@torch.no_grad()
def cache_attn(model, ds, raw, cache_dir, phase):
    """infer_bandbox 的缓存格式：dets（未做框 NMS 的前 50 个）、meta、attention 图。"""
    attn, metas = {}, {}
    for i in range(len(ds)):
        img, *_, meta = ds[i]
        a_logit = model(img.unsqueeze(0).to(tb.device))[3]
        attn[meta["stem"]] = torch.sigmoid(a_logit[0, 0]).float().cpu().numpy().astype(np.float16)
        metas[meta["stem"]] = {"orig_size": meta["orig_size"], "scale": meta["scale"]}
    cache_dir.mkdir(parents=True, exist_ok=True)
    json.dump({k: v[:50] for k, v in raw.items()}, open(cache_dir / f"dets_{phase}.json", "w"))
    json.dump(metas, open(cache_dir / f"meta_{phase}.json", "w"))
    np.savez_compressed(cache_dir / f"attn_{phase}.npz", **attn)


def export(model, ds, run_dir, phase):
    model.eval()
    raw = {}
    for i in range(len(ds)):
        img, *_, meta = ds[i]
        raw[meta["stem"]] = predict(model, img)
    for name, preds in ((f"preds_{phase}_raw.json", raw), (f"preds_{phase}.json", {k: nms(v)[:50] for k, v in raw.items()})):
        with open(run_dir / name, "w", encoding="utf-8") as f:
            json.dump(preds, f)
    return raw


def target_stats(ds):
    """训练集：每个目标的正样本格数，正样本格落在真实 band 上的比例。"""
    ks, on, lost = [], [], 0
    for stem in ds.stems:
        cells = ds.targets(stem, False)[4]
        for c, obj in zip(cells, ds.objs[stem]):
            lost += not c
            ks.append(len(c))
            if obj is None or not c:
                continue
            m = np.asarray(hbat.band_mask(dict(obj, tail=0.0), (IMG, IMG))) > 127
            on.append(np.mean([m[max(0, yi * S - 4):yi * S + 4, max(0, xi * S - 4):xi * S + 4].any() for xi, yi in c]))
    return {"n_targets": len(ks), "cells_per_target": float(np.mean(ks)), "frac_cells_on_band": float(np.mean(on)), "targets_without_cell": int(lost)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pos", required=True, choices=POS)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--mode", default="none", choices=["none", "abs"])
    ap.add_argument("--mask-dir", default="masks_band")
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    exp = args.exp or f"pos_{args.pos}"
    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    run_dir = Path(args.runs) / dataset_name / exp / (f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    tb.set_seed(args.seed)
    ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
    tr, va, te = (PosDataset(data_dir, p, args.pos, ann, args.mask_dir) for p in ("train", "val", "test"))
    stats = target_stats(tr)
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  pos={args.pos} seed={args.seed} data={data_dir.name} | {stats}", flush=True)
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    tl = DataLoader(tb.AugWrapper(tr), batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)

    model = tb.build_model(args.mode == "abs", "concat", args.seed)
    fingerprint = tb.init_fingerprint(model)
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for img, hm, wh, off, weight, band, _ in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                hm_logit, wh_p, off_p, a_logit = model(img, band)
                loss = focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
                if args.mode == "abs":
                    loss = loss + args.lam_att * tb.attn_loss_abs(a_logit, band)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        log_rows.append({"epoch": ep, "det_loss": tot / max(len(tl), 1)})
        if ep % 10 == 0 or ep == args.epochs:
            print(f"  epoch {ep}/{args.epochs}  det {log_rows[-1]['det_loss']:.4f}", flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)
    for phase, ds in (("val", va), ("test", te)):
        raw = export(model, ds, run_dir, phase)
        if args.mode == "abs":
            cache_attn(model, ds, raw, Path(args.runs) / "cache" / exp / run_dir.name, phase)
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, pos=args.pos, nms_iou=NMS_IOU, mode=args.mode, mask_dir=args.mask_dir,
                model="AttnBBoxNet baseline, positive-cell assignment changed", pretrained=False, augment=True, flip="geometric",
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16", model_selection="last epoch", train_minutes=round(train_minutes, 2),
                torch=torch.__version__, train_targets=stats, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
