"""实验 15 的补充检查：网络是不是靠双曲线本身判断（不用梯度，用实验 5 的信号编辑）。数据集 2，5 折合并的测试集。

对每个模型（某方法某 arm 的 fold f、seed s 的 final.pth），在每个真值目标的中心格附近（3×3 格）取热图最大分数：
  原图                 s0
  抹掉该目标的回波     s_erase  （实验 5 的 edit，α = 0，tail 1 × 厚度，厚度 × 1.25；其他目标不动）
  只保留所有目标的回波，band 外换成水平层位背景 L   s_bg
报：必要性 = s0 − s_erase 的均值（越大越依赖这个目标自己的回波）；背景敏感度 = |s0 − s_bg| 的均值（越小越不依赖背景）。
编辑好的图对所有模型相同。只用本机有权重的 seed（IWAC1：0–4）。

    python reliance.py --models orig:band orig:none pbt:band pbt:boxmask ... [--seeds 0 1 2 3 4]
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REV / "exp5_signal_edit"))
import ba_common as bc  # noqa: E402
import signal_edit as se  # noqa: E402
import train_basic as tb  # noqa: E402

RUNS = HERE / "runs"
REF = REV / "exp12_split_v2" / "runs"
CACHE = HERE / "runs" / "reliance_cache"


def edited_images():
    """{stem: dict(fold, img, erase=[每个目标抹掉后的图], bg=只留回波的图, centers=[(cx, cy)])}。缓存到磁盘。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / "edits.npz"
    meta_p = CACHE / "edits.json"
    if p.exists() and meta_p.exists():
        z = np.load(p)
        meta = json.load(open(meta_p))
        out = {}
        for stem, m in meta.items():
            out[stem] = dict(fold=m["fold"], centers=m["centers"], img=z[f"{stem}__0"],
                             erase=[z[f"{stem}__e{k}"] for k in range(len(m["centers"]))], bg=z[f"{stem}__bg"])
        return out
    arrays, meta, out = {}, {}, {}
    for fold, stem, path, gt in se.test_items():
        objs = se.band_objects(gt)
        I = se.load_gray(path)
        if I.shape != (se.IMG, se.IMG) or not objs:
            continue
        # 目标中心：用 band 的外接框（与 HBAT 派生框一致）
        centers, erase = [], []
        for k, o in enumerate(objs):
            m = se.target_mask(o, 0.0) > 0.5
            ys, xs = np.nonzero(m)
            if len(ys) == 0:
                continue
            centers.append(((xs.min() + xs.max() + 1) / 2.0, (ys.min() + ys.max() + 1) / 2.0))
            erase.append(se.edit(I, [o], 0.0, tail_k=1.0, thick=1.25, seed=k).astype(np.float32))
        if not centers:
            continue
        masks = [se.target_mask(o, 1.0, 1.25) for o in objs]
        M = np.clip(np.sum(masks, 0), 0, 1)
        excl = se.binary_dilation(M > 0, iterations=3)
        L = se.background(I, excl)
        m = np.clip(se.gaussian_filter(M, 1.0), 0, 1)
        bg = np.clip(L + m * (I - L), 0, 1).astype(np.float32)
        out[stem] = dict(fold=fold, centers=centers, img=I.astype(np.float32), erase=erase, bg=bg)
        arrays[f"{stem}__0"] = out[stem]["img"]; arrays[f"{stem}__bg"] = bg
        for k, e in enumerate(erase):
            arrays[f"{stem}__e{k}"] = e
        meta[stem] = dict(fold=fold, centers=centers)
    np.savez_compressed(p, **arrays)
    json.dump(meta, open(meta_p, "w"))
    return out


@torch.no_grad()
def peak_scores(model, imgs, centers):
    """imgs (n, 224, 224) → 每张图在对应中心 3×3 格里的最大 sigmoid(hm)。centers: 每张图一个 (cx, cy)。"""
    x = torch.from_numpy(np.stack(imgs)).unsqueeze(1).to(tb.device)
    hm = torch.sigmoid(model(x)[0].float())[:, 0]
    out = []
    for i, (cx, cy) in enumerate(centers):
        xi, yi = int(cx // 8), int(cy // 8)
        out.append(float(hm[i, max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].max()))
    return out


def load(method, arm, ds, fold, seed):
    M = importlib.import_module(f"methods.{method}")
    model = M.build(arm, seed)
    model.attn_override = None
    if method == "orig" and arm == "none":
        rd = REF / ds / "c_off_none" / f"f{fold}_seed{seed}"
    else:
        rd = RUNS / ds / f"c_ba_{method}_{arm}" / f"f{fold}_seed{seed}"
    if not (rd / "final.pth").exists():
        return None
    sd = torch.load(rd / "final.pth", map_location=tb.device)
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys and not [k for k in res.missing_keys if not k.endswith("hta_has")], res
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="method:arm")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="results/reliance.md")
    a = ap.parse_args()
    E = edited_images()
    print(f"{len(E)} 张图，{sum(len(v['centers']) for v in E.values())} 个目标", flush=True)
    rows = {}
    for spec in a.models:
        method, arm = spec.split(":")
        per_seed = []
        for seed in a.seeds:
            s0, se_, sb = [], [], []
            for fold in range(5):
                model = load(method, arm, "ds2", fold, seed)
                if model is None:
                    break
                for stem, d in E.items():
                    if d["fold"] != fold:
                        continue
                    n = len(d["centers"])
                    s0 += peak_scores(model, [d["img"]] * n, d["centers"])
                    se_ += peak_scores(model, d["erase"], d["centers"])
                    sb += peak_scores(model, [d["bg"]] * n, d["centers"])
            else:
                s0, se_, sb = map(np.array, (s0, se_, sb))
                per_seed.append(dict(s0=s0.mean(), nec=(s0 - se_).mean(), nec_rel=((s0 - se_) / np.maximum(s0, 1e-6)).mean(),
                                     bg=np.abs(s0 - sb).mean(), bg_signed=(sb - s0).mean()))
                continue
            print(f"[skip] {spec} seed {seed}: 缺权重", flush=True)
        if per_seed:
            rows[spec] = per_seed
            m = {k: np.mean([p[k] for p in per_seed]) for k in per_seed[0]}
            print(f"{spec:16s} seeds {len(per_seed)}  s0 {m['s0']:.3f}  必要性 {m['nec']:.3f}（相对 {m['nec_rel']:.2f}）  "
                  f"背景敏感 {m['bg']:.3f}（换背景后 {m['bg_signed']:+.3f}）", flush=True)
    L = ["# 实验 15：网络是不是靠双曲线本身判断（数据集 2，信号编辑，不用梯度）", "",
         "每个真值目标中心 3×3 格内的热图最大分数。必要性 = 抹掉该目标回波后分数降多少（大 = 靠它自己的回波）；"
         "背景敏感 = band 外换成水平层位背景后分数变化的绝对值（小 = 不靠背景）。seed 0–4 × 5 折。", "",
         "| 模型 | seeds | 原图分数 | 必要性（绝对 / 相对） | 背景敏感（|Δ| / 有符号 Δ） |", "|---|---|---|---|---|"]
    for spec, ps in rows.items():
        m = {k: np.mean([p[k] for p in ps]) for k in ps[0]}
        L.append(f"| {spec} | {len(ps)} | {m['s0']:.3f} | {m['nec']:.3f} / {m['nec_rel']:.2f} | {m['bg']:.3f} / {m['bg_signed']:+.3f} |")
    (HERE / a.out).parent.mkdir(exist_ok=True)
    (HERE / a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump({k: v for k, v in rows.items()}, open(HERE / a.out.replace(".md", ".json"), "w"), default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
