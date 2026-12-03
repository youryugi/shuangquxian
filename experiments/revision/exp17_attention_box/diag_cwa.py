"""实验 17 第 7 轮诊断：cwa 的注意力框在真值正样本格上的各边误差（验证集）。
python diag_cwa.py --method cwa --ds ds2 --fold 0 --seed 10 --runs runs_smoke17 [--gt]"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp15_band_attention"))
import ba_common as bc  # noqa: E402
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
import refine_with_band as rf  # noqa: E402
import cv2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="cwa"); ap.add_argument("--ds", default="ds2"); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--seed", type=int, default=10); ap.add_argument("--runs", default="runs_smoke17"); ap.add_argument("--gt", action="store_true")
ap.add_argument("--phase", default="val"); ap.add_argument("--opt", nargs="*", default=[])
args = ap.parse_args()
M = importlib.import_module(f"methods.{args.method}")
C = importlib.import_module("methods.cwa")
for it in args.opt:
    k, v = it.split("=", 1); C.OPTS[k] = json.loads(v)
pre = {"ds2": "c_", "ds1old": "d1old_", "ds1": "d1_s224_"}[args.ds]
data_dir = HERE.parent / "shared" / "datasets" / f"{args.ds}_f{args.fold}_s100_hbatbox"
rd = HERE.parent / "exp16_version_a" / args.runs / args.ds / f"{pre}ba_{args.method}_band" / f"f{args.fold}_seed{args.seed}"
manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
if args.ds == "ds2":
    ds = nl.AffDataset(data_dir, args.phase, "center", json.load(open(manifest["hbat_json"], encoding="utf-8")), "masks_band")
else:
    ds = tb.PreparedDataset(data_dir, args.phase, "masks_band")
model = M.build("band", args.seed)
model.load_state_dict(torch.load(rd / "final.pth", map_location=tb.device)); model.eval()
print("s", float(model.cwa_s), "seed", model.cwa_seed.tolist(), "stop", model.cwa_stop.tolist(), "margin", model.cwa_margin.tolist())
print("kern argmax Δ", (torch.softmax(model.cwa_kern, 1).argmax(1) - C.OPTS["R"]).tolist(), "E[Δ]", [round(float(x), 2) for x in (torch.softmax(model.cwa_kern, 1) * torch.arange(-4, 5, device=tb.device)).sum(1)])
G, S, IMG, P = 28, 8, 224, 56
rows = []
with torch.no_grad():
    for i in range(len(ds)):
        img, hm, wh, off, weight, band, meta = ds[i]
        img, wh, off, weight, band = [t.unsqueeze(0).to(tb.device) for t in (img, wh, off, weight, band)]
        _, yi, xi = torch.nonzero(weight[:, 0] > 0, as_tuple=True)
        if len(yi) == 0:
            continue
        gcx = (xi.float() + off[0, 0, yi, xi]) * S; gcy = (yi.float() + off[0, 1, yi, xi]) * S
        gw = wh[0, 0, yi, xi] * IMG; gh = wh[0, 1, yi, xi] * IMG
        gt = torch.stack([gcx - gw / 2, gcy - gh / 2, gcx + gw / 2, gcy + gh / 2], 1)
        model.attn_override = "gt" if args.gt else None
        model(img, band if args.gt else None)
        L = model.last
        ci = yi * G + xi
        reg, att, uni = L["reg"][0, ci], L["att"][0, ci], L["uni"][0, ci]
        n = torch.stack([(reg[:, 0] - att[:, 0]), (att[:, 2] - reg[:, 2])], 1)      # 注意力框比回归框往外多出的量（px）
        # 参照：后处理 fit 的规则（阈值 0.6 / 0.7、Voronoi、连通块、union / replace），种子 = 这些真值格的回归框
        A = band[0, 0].float().cpu().numpy() if args.gt else torch.sigmoid(model.attn_head(model.down3(model.down2(model.down1(img)[1])[1])[0]).float())[0, 0].cpu().numpy()
        dets = [r.tolist() + [1.0] for r in reg]
        fits = {}
        for thr in (0.6, 0.7):
            bb = cv2.resize(A, (IMG, IMG), interpolation=cv2.INTER_LINEAR) > thr
            for mode in ("union", "replace"):
                fits[f"fit{thr}{mode[0]}"] = torch.tensor([d[:4] for d in rf.refine_image(dets, bb, (1.0, 1.0), 0.1, mode)], device=reg.device, dtype=reg.dtype)

        def iou(p, q):
            iw = (torch.minimum(p[:, 2], q[:, 2]) - torch.maximum(p[:, 0], q[:, 0])).clamp(min=0)
            ih = (torch.minimum(p[:, 3], q[:, 3]) - torch.maximum(p[:, 1], q[:, 1])).clamp(min=0)
            return iw * ih / ((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) + (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1]) - iw * ih)
        for k in range(len(yi)):
            rows.append(dict(reg=(reg[k] - gt[k]).tolist(), att=(att[k] - gt[k]).tolist(), uni=(uni[k] - gt[k]).tolist(),
                             iou_reg=float(iou(reg, gt)[k]), iou_att=float(iou(att, gt)[k]), iou_uni=float(iou(uni, gt)[k]), gw=float(gw[k]), n=n[k].tolist(),
                             **{kk: (v[k] - gt[k]).tolist() for kk, v in fits.items()}, **{"iou_" + kk: float(iou(v, gt)[k]) for kk, v in fits.items()}))
print(f"{len(rows)} 个真值目标（{args.phase}，{'真值图' if args.gt else '预测图'}）；各边误差 = 预测 − 真值（px）：左 上 右 下（负 = 左 / 上边往外）")
for k in ("reg", "att", "uni", "fit0.6u", "fit0.7u", "fit0.6r", "fit0.7r"):
    e = np.array([r[k] for r in rows])
    io = np.array([r[f"iou_{k}"] for r in rows])
    print(f"  {k}: 均值 {np.round(e.mean(0), 1).tolist()}  |误差|中位 {np.round(np.median(np.abs(e), 0), 1).tolist()}  |误差|90% {np.round(np.percentile(np.abs(e), 90, 0), 1).tolist()}"
          f"  IoU 均值 {io.mean():.3f}  IoU≥0.5 {np.mean(io >= 0.5):.3f}")
gw = np.array([r["gw"] for r in rows]); e = np.array([r["att"] for r in rows])
aw = gw + e[:, 2] - e[:, 0]
print(f"  注意力框宽 / 真值宽：超过 1.3 倍的比例 {np.mean(aw > 1.3 * gw):.3f}，不到 0.7 倍的比例 {np.mean(aw < 0.7 * gw):.3f}")
