"""实验 9：让 band attention 真正决定"每个位置去哪里取信息"（band 引导的 Non-local 融合）。

检测器、band 标注、band 监督的 attention 头、concat 融合都与实验 1 相同；在融合之后、检测头之前加一个 Non-local
（28×28，每格可以从全图任何一格取特征），改的只是"谁来决定它看哪里"：

    --method off    不加 Non-local（复现检查：等于实验 1 / 实验 7 的 run）
    --method nl     普通 Non-local：看哪里完全自己学（对照）
    --method bias   band 图当注意力权重：每格取特征时，各位置的权重再乘上预测的 band 概率（logit 加 log(A + EPS)）
    --method aff    直接监督注意力：框内或 band 上的格，注意力要落在"它自己那条双曲线的 band"上（没有 attention 头）
    --arm none      没有 attention 头（off、nl）
    --arm band      attention 头用 band 监督（off、nl、bias）；aff 时注意力的目标 = 该目标自己的 band
    --arm boxmask   同结构，band 换成填实的框（bias、aff 的对照）
    --arm unsup     同结构，attention 头不监督（bias 的对照）
    --pos center / boxtop   正样本 = 框中心格（实验 1）/ 框反推的顶点（实验 7）

数据集 1（d1_s224_*，--copy-sampling one）：用实验 1 的数据管线（640 原图缩到 224、每轮每个 item 取一份副本），只支持
框中心正样本和 off / nl / bias；--method off 时与 d1_s224_{none,abs,boxmask} 逐位相同。

配对初始化：backbone 和检测头按 seed；attention 头和融合层按 seed + 10000（同实验 1）；Non-local 按 seed + 20000，
各 arm 相同。数据顺序、翻转与实验 1 相同（--workers 1）。EPS、LAM_AFF 开跑前定死，不调。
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path"):
    sys.path.insert(0, str(REV / p))
import train_basic as tb  # noqa: E402
import train_pos as tp  # noqa: E402
from evaluate import evaluate_run  # noqa: E402
from train_path import export_and_cache  # noqa: E402

IMG, G = tp.IMG, tp.G
N = G * G
EPS = 0.02        # bias：band 概率的下限，band 外的位置权重最多压到约 1/50
LAM_AFF = 0.5     # aff：注意力监督损失的权重
METHODS = ("off", "nl", "bias", "aff")
ARMS = ("none", "band", "boxmask", "unsup")
VALID = {"off": ("none", "band", "boxmask"), "nl": ("none", "band"), "bias": ("band", "boxmask", "unsup"), "aff": ("band", "boxmask")}


# ───────────────────────── 数据：每个目标自己的 band / 框占哪些格 ─────────────────────────
def to_cells(mask):
    """224×224 的 0/1 掩码 → 28×28 的格（该格 8×8 像素里有 1/4 以上属于掩码）。"""
    return mask.reshape(G, IMG // G, G, IMG // G).mean((1, 3)) > 0.25


class AffDataset(tp.PosDataset):
    """tp.PosDataset，meta 里多带三样：aff_owner（每格属于哪个目标，−1 = 不监督）、aff_band / aff_boxmask（每个目标的 band / 框占的格）。
    一格落在多个目标里时归面积小的那个；没有 band 参数的目标不监督。"""

    _inst_cache = None

    def instances(self, stem):
        if self._inst_cache is None:
            self._inst_cache = {}
        if stem not in self._inst_cache:
            band, box, area = [], [], []
            for (x1, y1, x2, y2), obj in zip(self.gt[stem]["boxes"], self.objs[stem]):
                if obj is None:
                    continue
                m = (np.asarray(tp.hbat.band_mask(obj, (IMG, IMG))) > 127).astype(np.float32)
                b = np.zeros((IMG, IMG), np.float32)
                b[int(math.floor(y1)):int(math.ceil(y2)), int(math.floor(x1)):int(math.ceil(x2))] = 1.0
                if to_cells(m).any():
                    band.append(to_cells(m)); box.append(to_cells(b)); area.append((x2 - x1) * (y2 - y1))
            z = np.zeros((0, G, G), bool)
            self._inst_cache[stem] = (np.stack(band) if band else z, np.stack(box) if box else z, area)
        return self._inst_cache[stem]

    def encode(self, idx, flip=False):
        out = super().encode(idx, flip=flip)
        band, box, area = self.instances(self.stems[idx])
        if flip:
            band, box = band[:, :, ::-1], box[:, :, ::-1]
        owner = np.full((G, G), -1, np.int64)
        for i in sorted(range(len(area)), key=lambda i: -area[i]):
            owner[band[i] | box[i]] = i
        meta = dict(out[-1], aff_owner=torch.from_numpy(owner.reshape(-1)),
                    aff_band=torch.from_numpy(np.ascontiguousarray(band).reshape(len(area), N).astype(np.float32)),
                    aff_boxmask=torch.from_numpy(np.ascontiguousarray(box).reshape(len(area), N).astype(np.float32)))
        return (*out[:-1], meta)


def own_mass(attn, metas, kind):
    """attn (B, N, N)：每个被监督的格，注意力落在"它自己那个目标的 band（或框）"上的总量。返回 (mass (B, N), 是否监督 (B, N))。"""
    target = torch.zeros_like(attn)
    sel = torch.zeros(attn.shape[:2], dtype=torch.bool, device=attn.device)
    for b, m in enumerate(metas):
        owner = m["aff_owner"].to(attn.device)
        if (owner >= 0).any():
            target[b] = m[f"aff_{kind}"].to(attn.device)[owner.clamp(min=0)]
            sel[b] = owner >= 0
    return (attn * target).sum(-1), sel


def affinity_loss(attn, metas, kind):
    mass, sel = own_mass(attn, metas, kind)
    return -(torch.log(mass.clamp(min=1e-6)) * sel).sum() / sel.sum().clamp(min=1)


# ───────────────────────── 模型 ─────────────────────────
class GuidedNonLocal(nn.Module):
    """Non-local（embedded Gaussian，不子采样，输出卷积零初始化）。key_bias (B, 1, H, W)：加在每个被取位置的 logit 上。"""

    def __init__(self, ch):
        super().__init__()
        self.inter = ch // 2
        self.theta = nn.Conv2d(ch, self.inter, 1)
        self.phi = nn.Conv2d(ch, self.inter, 1)
        self.g = nn.Conv2d(ch, self.inter, 1)
        self.out = nn.Conv2d(self.inter, ch, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, key_bias=None):
        b, _, h, w = x.shape
        q = self.theta(x).flatten(2).transpose(1, 2)
        logits = torch.bmm(q, self.phi(x).flatten(2)).float() / self.inter ** 0.5
        if key_bias is not None:
            logits = logits + key_bias.float().flatten(1).unsqueeze(1)
        attn = torch.softmax(logits, dim=-1)
        v = self.g(x).flatten(2).transpose(1, 2)
        y = torch.bmm(attn.to(v.dtype), v).transpose(1, 2).reshape(b, self.inter, h, w)
        return x + self.out(y), attn


class GuidedNet(tb.AttnBBoxNet):
    def __init__(self, method, use_attn, seed):
        super().__init__(in_ch=1, base_ch=tb.BASE_CH, use_attn=use_attn, fuse="concat")
        self.method, self.last_attn = method, None
        torch.manual_seed(seed + 20000)
        if method != "off":
            self.nl = GuidedNonLocal(tb.BASE_CH * 8)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = gate = None
        if self.use_attn:
            a_logit = self.attn_head(f3)
            gate = F.avg_pool2d(torch.sigmoid(a_logit), 2)
            feat = self.fuse_conv(torch.cat([feat, gate], dim=1))
        if self.method != "off":
            feat, self.last_attn = self.nl(feat, torch.log(gate + EPS) if self.method == "bias" else None)
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def build(method, arm, seed):
    use_attn = arm != "none" and method != "aff"
    torch.manual_seed(seed)
    shared = tb.AttnBBoxNet(in_ch=1, base_ch=tb.BASE_CH, use_attn=False, fuse="concat")
    torch.manual_seed(seed + 10000 if use_attn else seed)
    model = GuidedNet(method, use_attn, seed)
    res = model.load_state_dict(shared.state_dict(), strict=False)
    assert not res.unexpected_keys and all(k.startswith(("attn_head.", "fuse_conv.", "nl.")) for k in res.missing_keys), res
    return model.to(tb.device)


@torch.no_grad()
def attention_on_band(model, ds):
    """测试用：框内或 band 上的格，注意力有多少落在它自己那条 band 上（按格平均）。"""
    model.eval()
    tot = cnt = 0.0
    for i in range(len(ds)):
        img, *_, meta = ds[i]
        model(img.unsqueeze(0).to(tb.device))
        mass, sel = own_mass(model.last_attn, [meta], "band")
        tot += float((mass * sel).sum()); cnt += float(sel.sum())
    return tot / cnt if cnt else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--pos", required=True, choices=("center", "boxtop"))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--input-size", type=int, default=IMG)
    ap.add_argument("--copy-sampling", default="all", choices=["all", "one"])
    ap.add_argument("--eps", type=float, default=EPS, help="bias：band 概率的下限；0.001 = 几乎只从 band 上取信息（c_strict_*）")
    args = ap.parse_args()
    globals()["EPS"] = args.eps
    assert args.input_size == IMG, "Non-local 的格数按 224 输入写死"
    assert args.arm in VALID[args.method], f"--method {args.method} 只配 --arm {VALID[args.method]}"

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
    model = None
    mask_dir = "masks_box" if (args.arm == "boxmask" and args.method != "aff") else "masks_band"
    plain = dataset_name != "ds2"      # 数据集 1：实验 1 的数据管线
    if plain:
        assert args.pos == "center" and args.method != "aff", "数据集 1 只支持框中心正样本和 off / nl / bias"
        tr, va, te = (tb.PreparedDataset(data_dir, p, mask_dir) for p in ("train", "val", "test"))
    else:
        ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
        tr, va, te = (AffDataset(data_dir, p, args.pos, ann, mask_dir) for p in ("train", "val", "test"))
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
    lam = 0.0 if args.arm == "unsup" else args.lam_att

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = aff_tot = 0.0
        for img, hm, wh, off, weight, band, metas in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                hm_logit, wh_p, off_p, a_logit = model(img, band)
                loss = tp.focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
                if model.use_attn:
                    loss = loss + lam * tb.attn_loss_abs(a_logit, band)
            if args.method == "aff":
                aff = affinity_loss(model.last_attn, metas, args.arm)
                loss = loss + LAM_AFF * aff
                aff_tot += aff.item()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        nb = max(len(tl), 1)
        log_rows.append({"epoch": ep, "loss": tot / nb, "aff_loss": aff_tot / nb})
        if ep % 20 == 0 or ep == args.epochs:
            print(f"  epoch {ep}/{args.epochs}  loss {tot / nb:.4f}  aff {aff_tot / nb:.4f}", flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)
    model.oracle = False
    iou = {p: export_and_cache(model, ds, run_dir, cache, p, args.pos) for p, ds in (("val", va), ("test", te))}
    on_band = attention_on_band(model, te) if (args.method != "off" and not plain) else None
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, method=args.method, arm=args.arm, pos=args.pos,
                mode="abs" if model.use_attn else "none", mask_dir=mask_dir, lam_att=lam if model.use_attn else None,
                eps=EPS, lam_aff=LAM_AFF if args.method == "aff" else None, params_M=round(n_params / 1e6, 4),
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16", augment=True, flip="geometric", model_selection="last epoch",
                train_minutes=round(train_minutes, 2), torch=torch.__version__, attn_band_iou=iou, attention_on_own_band_test=on_band,
                args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | band IoU {iou['test']} | attn on own band {on_band} "
          f"| {n_params / 1e6:.3f} M, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
