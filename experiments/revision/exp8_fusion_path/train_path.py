"""实验 8：改 band 进入检测器的结构（融合位置 / 融合后的长条卷积 / attention 头的全局上下文）。

    --variant orig     原结构（复现用；--pos center 时与 hbatbox_flipfix_* 逐位相同，boxtop 时与 pos_boxtop* 相同）
    --variant early    融合挪到 bottleneck 之前：down3 之后的 28×28×128 与池化到 28×28 的 band 拼接 → 1×1 卷积回 128 → bottleneck
    --variant strip    原融合之后加长条卷积块（depthwise 1×9、9×1，再 1×1，残差，最后的 BN 零初始化）
    --variant nlattn   attention 头之前加 Non-local（只在 attention 分支上，检测通路不经过它；输出卷积零初始化）
    --arm none         无注意力（只有 orig、strip 有意义）
    --arm band         attention 用 band mask 监督
    --arm boxmask      同结构，监督换成填实的框（masks_box）
    --arm unsup        结构同 band 臂，attention 损失权重 0（不监督；对照"多出来的层"本身）
    --arm oracle       没有 attention 头，真实 band 直接送进融合（训练和推理都给）：这条通路最多值多少
    --pos center       正样本 = 框中心格（实验 1 的训练、解码、损失原样）
    --pos boxtop       正样本 = 框反推的顶点（实验 7 的训练、解码、损失原样）

backbone 和检测头按实验 1 的 seed 初始化，各 arm 逐参数相同；attention 头 / 融合层按 seed + 10000（与实验 1 相同）；
本实验新加的层在 seed + 20000 之后单独构造，同一 variant 的各 arm 初始化相同。数据顺序、翻转与实验 1 相同（--workers 1）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive"):
    sys.path.insert(0, str(REV / p))
import train_basic as tb  # noqa: E402
import train_pos as tp  # noqa: E402
from attn_blocks import NonLocalBlock  # noqa: E402
from evaluate import evaluate_run  # noqa: E402

VARIANTS = ("orig", "early", "strip", "nlattn")
ARMS = ("none", "band", "boxmask", "unsup", "oracle")
NEW_KEYS = ("attn_head.", "fuse_conv.", "early_fuse.", "strip.", "attn_ctx.")


class StripBlock(nn.Module):
    """长条卷积：depthwise 1×k → k×1（28×28 上 k = 9，从一格向四周各伸 4 格 = 32 px）→ BN、ReLU → 1×1 混通道 → BN（γ = 0）→ 残差。"""

    def __init__(self, ch, k=9):
        super().__init__()
        self.h = nn.Conv2d(ch, ch, (1, k), padding=(0, k // 2), groups=ch, bias=False)
        self.v = nn.Conv2d(ch, ch, (k, 1), padding=(k // 2, 0), groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.pw = nn.Conv2d(ch, ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        nn.init.zeros_(self.bn2.weight)

    def forward(self, x):
        return x + self.bn2(self.pw(F.relu(self.bn1(self.v(self.h(x))))))


class PathNet(tb.AttnBBoxNet):
    def __init__(self, variant, use_attn, oracle, seed):
        super().__init__(in_ch=1, base_ch=tb.BASE_CH, use_attn=use_attn, fuse="concat", oracle=oracle)
        self.variant = variant
        ch3, mid = tb.BASE_CH * 4, tb.BASE_CH * 8
        torch.manual_seed(seed + 20000)
        if variant == "early" and (use_attn or oracle):
            del self.fuse_conv
            self.early_fuse = nn.Sequential(nn.Conv2d(ch3 + 1, ch3, 1, bias=False), nn.BatchNorm2d(ch3), nn.ReLU(inplace=True))
        if variant == "strip":
            self.strip = StripBlock(mid)
        if variant == "nlattn" and use_attn:
            self.attn_ctx = NonLocalBlock(ch3)

    def _attention(self, f3, band):
        if self.use_attn:
            a_logit = self.attn_head(self.attn_ctx(f3) if self.variant == "nlattn" else f3)
            return a_logit, torch.sigmoid(a_logit)
        if self.oracle:
            assert band is not None, "oracle 需要真实带"
            return None, band.to(f3.dtype)
        return None, None

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        if self.variant == "early":
            a_logit, A = self._attention(f3, band)
            if A is not None:
                x = self.early_fuse(torch.cat([x, F.avg_pool2d(A, 2)], dim=1))
            feat = self.bottleneck(x)
        else:
            feat = self.bottleneck(x)                       # 与原结构同样的计算顺序（orig 逐位复现）
            a_logit, A = self._attention(f3, band)
            if A is not None:
                feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1))
        if self.variant == "strip":
            feat = self.strip(feat)
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def build(variant, arm, seed):
    use_attn, oracle = arm in ("band", "boxmask", "unsup"), arm == "oracle"
    torch.manual_seed(seed)
    shared = tb.AttnBBoxNet(in_ch=1, base_ch=tb.BASE_CH, use_attn=False, fuse="concat")
    torch.manual_seed(seed if arm == "none" else seed + 10000)
    model = PathNet(variant, use_attn, oracle, seed)
    res = model.load_state_dict(shared.state_dict(), strict=False)
    assert not res.unexpected_keys and all(k.startswith(NEW_KEYS) for k in res.missing_keys), res
    return model.to(tb.device)


class _WithBand:
    """tp.predict 只传图；oracle 时把真实带一起传进去。"""

    def __init__(self, model, band):
        self.model, self.band = model, band

    def __call__(self, x):
        return self.model(x, self.band)


@torch.no_grad()
def export_and_cache(model, ds, run_dir, cache, phase, pos):
    """写 preds_<phase>.json（各自沿用实验 1 / 实验 7 的解码）；有 attention 时缓存给拟合定框用，返回 band IoU。"""
    model.eval()
    raw, preds, attn, metas, inter, union = {}, {}, {}, {}, 0.0, 0.0
    for i in range(len(ds)):
        img, *_, band, meta = ds[i]
        stem = meta["stem"]
        b = band.unsqueeze(0).to(tb.device) if model.oracle else None
        if pos == "center":
            raw[stem], A = tb.predict(model, img.unsqueeze(0), meta, 0.001, 50, b)
            preds[stem] = raw[stem]
        else:
            raw[stem] = tp.predict(_WithBand(model, b), img)
            preds[stem] = tp.nms(raw[stem])[:50]
            a_logit = model(img.unsqueeze(0).to(tb.device), b)[3]
            A = torch.sigmoid(a_logit[0, 0]).float().cpu().numpy() if a_logit is not None else None
        if A is not None:
            attn[stem] = A.astype(np.float16)
            metas[stem] = {"orig_size": meta["orig_size"], "scale": meta["scale"]}
            gt = band[0].numpy() > 0.5
            # 实验 19：区域图分辨率与掩码不同时（112×112 对 56×56），先面积插值到掩码尺寸再算 IoU（尺寸相同时不变）
            ab = (cv2.resize(A.astype(np.float32), gt.shape[::-1], interpolation=cv2.INTER_AREA) if A.shape != gt.shape else A) > 0.5
            inter += float((ab & gt).sum()); union += float((ab | gt).sum())
    with open(run_dir / f"preds_{phase}.json", "w", encoding="utf-8") as f:
        json.dump(preds, f)
    if attn:
        cache.mkdir(parents=True, exist_ok=True)
        json.dump({k: v[:50] for k, v in raw.items()}, open(cache / f"dets_{phase}.json", "w"))
        json.dump(metas, open(cache / f"meta_{phase}.json", "w"))
        np.savez_compressed(cache / f"attn_{phase}.npz", **attn)
    return inter / union if union > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--pos", required=True, choices=("center", "boxtop"))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    assert not (args.arm == "none" and args.variant in ("early", "nlattn")), "early / nlattn 没有 none arm（结构等于原 baseline）"
    assert not (args.arm == "oracle" and args.variant == "nlattn"), "oracle 没有 attention 头，nlattn 无意义"

    exp = args.exp or f"{'c' if args.pos == 'center' else 't'}_{args.variant}_{args.arm}"
    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    tag = f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}"
    run_dir = Path(args.runs) / dataset_name / exp / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.runs) / "cache" / exp / tag
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    tb.set_seed(args.seed)
    lam = 0.0 if args.arm == "unsup" else args.lam_att
    mask_dir = "masks_box" if args.arm == "boxmask" else "masks_band"
    if args.pos == "center":
        tr, va, te = (tb.PreparedDataset(data_dir, p, mask_dir) for p in ("train", "val", "test"))
    else:
        ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
        tr, va, te = (tp.PosDataset(data_dir, p, args.pos, ann, mask_dir) for p in ("train", "val", "test"))
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    tl = DataLoader(tb.AugWrapper(tr), batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)

    model = build(args.variant, args.arm, args.seed)
    fingerprint = tb.init_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    mode = "abs" if model.use_attn else ("oracle" if model.oracle else "none")

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for img, hm, wh, off, weight, band, _ in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                if args.pos == "center":
                    loss = tb.compute_loss(model, img, hm, wh, off, weight, band, mode, lam)[0]
                else:
                    hm_logit, wh_p, off_p, a_logit = model(img, band)
                    loss = tp.focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
                    if mode == "abs":
                        loss = loss + lam * tb.attn_loss_abs(a_logit, band)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        log_rows.append({"epoch": ep, "loss": tot / max(len(tl), 1)})
        if ep % 20 == 0 or ep == args.epochs:
            print(f"  epoch {ep}/{args.epochs}  loss {log_rows[-1]['loss']:.4f}", flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)
    iou = {p: export_and_cache(model, ds, run_dir, cache, p, args.pos) for p, ds in (("val", va), ("test", te))}
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, variant=args.variant, arm=args.arm, pos=args.pos, mode=mode,
                mask_dir=mask_dir, lam_att=lam if mode == "abs" else None, params_M=round(n_params / 1e6, 4),
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16", augment=True, flip="geometric", model_selection="last epoch",
                train_minutes=round(train_minutes, 2), torch=torch.__version__, attn_band_iou=iou, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | band IoU {iou['test']} | {n_params / 1e6:.3f} M, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
