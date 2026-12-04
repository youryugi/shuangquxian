"""实验 19 第 2 轮汇总（数据集 2，seed 10–12，5 折合并）：224 层、距离场几何头。→ results/r2.md

F1 用合并验证集选的阈值、IoU 0.5；fit 在 seed 10–12 的合并验证集上重新选参（参照组也是）。只有 3 个 seed：看方向和胜负，CI 只作参考。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report19 as r  # noqa: E402
from aggregate_cv import paired  # noqa: E402

r.v2.RUNS = HERE / "runs_r2"
DS, PRE, SEEDS = "ds2", "c_", [10, 11, 12]
ROWS = [("无注意力 baseline", "orig_none"), ("论文原方法", "orig_band"), ("box-mask（原头）", "orig_boxmask"),
        ("FPN 112（第 1 轮 fpr）", "fpr_band"), ("FPN 112 + 顶点几何（第 1 轮 fpg）", "fpg_band"),
        ("FPN 224（fpr224）", "fpr224_band"), ("FPN 224 + 距离场（fpd224）", "fpd224_band"), ("FPN 224 + 距离场，box-mask", "fpd224_boxmask")]
PAIRS = [("224 层（都 + fit）", "fpr_band:fit", "fpr224_band:fit"),
         ("距离场几何头（都 + fit）", "fpr224_band:fit", "fpd224_band:fit"),
         ("距离场版 + fit 对论文主方法 + fit", "orig_band:fit", "fpd224_band:fit"),
         ("距离场版 + fit 对第 1 轮 fpg + fit", "fpg_band:fit", "fpd224_band:fit"),
         ("网络输出：距离场版对无注意力 baseline", "orig_none:net", "fpd224_band:net"),
         ("网络输出：距离场版对论文原方法", "orig_band:net", "fpd224_band:net"),
         ("网络输出：距离场几何头（fpd224 − fpr224）", "fpr224_band:net", "fpd224_band:net"),
         ("网络输出：换均匀图 → 自己的图（距离场版）", "fpd224_band:uni", "fpd224_band:net"),
         ("band vs box-mask（距离场版，+ fit）", "fpd224_boxmask:fit", "fpd224_band:fit"),
         ("band vs box-mask（距离场版，网络输出）", "fpd224_boxmask:net", "fpd224_band:net")]


def main():
    vals = {}

    def get(k):
        if k not in vals:
            vals[k] = r.values(DS, PRE, None, SEEDS, k)
        return vals[k]
    L = ["# 实验 19 第 2 轮：FPN 加 224 层 + 距离场几何头（数据集 2，seed 10–12）", "",
         "测试 F1（5 折合并，3 seeds 均值），括号里 AP50。fit 参数在 seed 10–12 的合并验证集上选。", "",
         "| 方法 | 测试 band IoU | 网络输出 | 换均匀图 | + fit |", "|---|---|---|---|---|"]
    for name, arm in ROWS:
        net = get(f"{arm}:net")
        row = [name, "", f"{net[0].mean():.3f} ({net[1].mean():.3f})", "", ""]
        if arm != "orig_none":
            row[1] = f"{r.band_iou(DS, PRE, arm, SEEDS):.3f}"
            try:
                row[3] = f"{get(f'{arm}:uni')[0].mean():.3f}"
            except FileNotFoundError:
                pass
            fi = get(f"{arm}:fit"); row[4] = f"{fi[0].mean():.3f} ({fi[1].mean():.3f})"
        L.append("| " + " | ".join(row) + " |")
    L += ["", "| 比较 | A | B | Δ F1 | 每个 seed 的 Δ | Δ AP50 |", "|---|---|---|---|---|---|"]
    for desc, a, b in PAIRS:
        pa, pb = get(a), get(b)
        p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
        L.append(f"| {desc} | {a} {pa[0].mean():.3f} | {b} {pb[0].mean():.3f} | {p['delta_mean']:+.3f}（{p['wins']}/{p['losses']}） | "
                 f"{', '.join(f'{x:+.3f}' for x in p['per_seed_delta'])} | {q['delta_mean']:+.3f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
