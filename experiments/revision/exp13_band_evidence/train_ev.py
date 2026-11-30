"""实验 13：让注意力落到 band 上、但不用 Non-local 的两种做法。都建在论文原方法（band 监督的注意力头 + concat 融合）上。

  --method ev   ① 监督网络的判断依据（"right for the right reasons"，Ross et al. 2017 的思路）。
                训练时，每张图所有目标的正样本格热图 logit 之和对输入图求梯度（double backprop）；
                |梯度| 落在允许区域以外的比例作为一项损失（权重 --lam-ev）。允许区域 = 本图的监督掩码（band 或框）向外扩 1 格（4 px）。
                推理时网络与对应的原结构完全相同，不多任何模块。
  --method lw   ② band 加权的局部注意力。融合后的 28×28 特征，每格在 K×K 格窗口内按预测的 band 概率加权平均（权重就是 band 图，
                没有自己学的注意力权重），再经 1×1 卷积 + BN（γ 零初始化）残差加回。

  --arm plain   ev：没有注意力头，允许区域用 band 掩码；lw：没有注意力头，权重恒为 1（普通局部平均，只多上下文的对照）
  --arm band    原 band 融合 + 上面的做法
  --arm boxmask 原 box-mask 融合 + 同样的做法（允许区域 / 权重都来自框）—— band 形状的对照

数据、正样本（--pos center / boxtop）、配对初始化、数据顺序与实验 9 的 train_nl.py 相同（--workers 1）；
--method ev --lam-ev 0 与 train_nl.py --method off 逐位相同。LAM_EV、K 开跑前定死，不调。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
import train_pos as tp  # noqa: E402
from evaluate import evaluate_run  # noqa: E402
from train_path import export_and_cache  # noqa: E402

LAM_EV = 0.5      # ①：判断依据损失的权重（和 attention 损失的 0.7 同一量级）
K = 9             # ②：局部窗口，28×28 上 9 格 = 72 px，约一条双曲线的宽度
ARM_TO_NL = {"plain": "none", "band": "band", "boxmask": "boxmask"}


class LocalBandNet(tb.AttnBBoxNet):
    """②：原结构 + band 加权的局部汇集。"""

    def __init__(self, use_attn, seed, k=K):
        super().__init__(in_ch=1, base_ch=tb.BASE_CH, use_attn=use_attn, fuse="concat")
        mid = tb.BASE_CH * 8
        self.k = k
        torch.manual_seed(seed + 20000)
        self.lw_proj = nn.Sequential(nn.Conv2d(mid, mid, 1, bias=False), nn.BatchNorm2d(mid))
        nn.init.zeros_(self.lw_proj[1].weight)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = None
        if self.use_attn:
            a_logit = self.attn_head(f3)
            w = F.avg_pool2d(torch.sigmoid(a_logit), 2)
            feat = self.fuse_conv(torch.cat([feat, w], dim=1))
        else:
            w = torch.ones_like(feat[:, :1])
        num = F.avg_pool2d(feat * w, self.k, stride=1, padding=self.k // 2)
        den = F.avg_pool2d(w, self.k, stride=1, padding=self.k // 2)
        feat = feat + self.lw_proj(num / (den + 1e-3))
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def build(method, arm, seed):
    if method == "ev":
        return nl.build("off", ARM_TO_NL[arm], seed)           # 与 train_nl.py --method off 同一个网络、同一套初始化
    use_attn = arm != "plain"
    torch.manual_seed(seed)
    shared = tb.AttnBBoxNet(in_ch=1, base_ch=tb.BASE_CH, use_attn=False, fuse="concat")
    torch.manual_seed(seed + 10000 if use_attn else seed)
    model = LocalBandNet(use_attn, seed)
    res = model.load_state_dict(shared.state_dict(), strict=False)
    assert not res.unexpected_keys and all(k.startswith(("attn_head.", "fuse_conv.", "lw_proj.")) for k in res.missing_keys), res
    return model.to(tb.device)


def allowed_region(band):
    """band：(B, 1, 56, 56) 的监督掩码（band 或框）→ 向外扩 1 格（4 px）→ 放大到 224×224。"""
    return F.interpolate(F.max_pool2d(band[:, :1], 3, stride=1, padding=1), scale_factor=4, mode="nearest")


def evidence_outside(hm_logit, img, pos, band, create_graph):
    """每张图：正样本格 logit 之和对输入的 |梯度|，落在允许区域以外的比例。返回 (每张图的比例, 是否有效)。"""
    s = (hm_logit.float() * pos).sum()
    g, = torch.autograd.grad(s, img, create_graph=create_graph)
    a = g.abs()
    out = (a * (1.0 - allowed_region(band))).flatten(1).sum(1)
    tot = a.flatten(1).sum(1)
    ok = (pos.flatten(1).sum(1) > 0) & (band.flatten(1).sum(1) > 0) & (tot > 0)
    return out / tot.clamp(min=1e-12), ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, choices=("ev", "lw"))
    ap.add_argument("--arm", required=True, choices=tuple(ARM_TO_NL))
    ap.add_argument("--pos", required=True, choices=("center", "boxtop"))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--lam-ev", type=float, default=LAM_EV)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--copy-sampling", default="all", choices=["all", "one"])
    ap.add_argument("--input-size", type=int, default=224)
    args = ap.parse_args()
    assert args.input_size == 224

    exp = args.exp or f"{'c' if args.pos == 'center' else 't'}_{args.method}_{args.arm}"
    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    tag = f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}"
    run_dir = Path(args.runs) / dataset_name / exp / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.runs) / "cache" / exp / tag
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    tb.set_seed(args.seed)
    mask_dir = "masks_box" if args.arm == "boxmask" else "masks_band"
    plain = dataset_name != "ds2"
    if plain:
        assert args.pos == "center"
        tr, va, te = (tb.PreparedDataset(data_dir, p, mask_dir) for p in ("train", "val", "test"))
    else:
        ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
        tr, va, te = (nl.AffDataset(data_dir, p, args.pos, ann, mask_dir) for p in ("train", "val", "test"))
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    train_view = tb.OneCopyWrapper(tr, True) if args.copy_sampling == "one" else tb.AugWrapper(tr)
    tl = DataLoader(train_view, batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)

    model = build(args.method, args.arm, args.seed)
    fingerprint = tb.init_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    use_ev = args.method == "ev" and args.lam_ev > 0

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = ev_tot = ev_n = 0.0
        for img, hm, wh, off, weight, band, _ in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            if use_ev:
                img.requires_grad_(True)
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                hm_logit, wh_p, off_p, a_logit = model(img, band)
                loss = tp.focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
                if model.use_attn:
                    loss = loss + args.lam_att * tb.attn_loss_abs(a_logit, band)
            if use_ev:
                frac, ok = evidence_outside(hm_logit, img, (weight > 0).to(hm_logit.dtype), band, create_graph=True)
                if ok.any():
                    ev = frac[ok].mean()
                    loss = loss + args.lam_ev * ev
                    ev_tot += float(ev.detach()); ev_n += 1
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        nb = max(len(tl), 1)
        log_rows.append({"epoch": ep, "loss": tot / nb, "evidence_outside": ev_tot / max(ev_n, 1)})
        if ep % 20 == 0 or ep == args.epochs:
            print(f"  epoch {ep}/{args.epochs}  loss {tot / nb:.4f}  evidence outside {ev_tot / max(ev_n, 1):.3f}", flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)
    model.eval()
    iou = {p: export_and_cache(model, ds, run_dir, cache, p, args.pos if not plain else "center") for p, ds in (("val", va), ("test", te))}
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, method=args.method, arm=args.arm, pos=args.pos,
                mode="abs" if model.use_attn else "none", mask_dir=mask_dir, lam_att=args.lam_att if model.use_attn else None,
                lam_ev=args.lam_ev if args.method == "ev" else None, k=K if args.method == "lw" else None, params_M=round(n_params / 1e6, 4),
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16", augment=True, flip="geometric", model_selection="last epoch",
                train_minutes=round(train_minutes, 2), torch=torch.__version__, attn_band_iou=iou, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | {n_params / 1e6:.3f} M, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
