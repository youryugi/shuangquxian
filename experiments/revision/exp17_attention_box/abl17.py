"""实验 17 第 6 轮消融：pbst band + fit 的收益来自哪个模块（在 v2 工作副本里运行）。

    python abl17.py            # → results/abl_pbst.md

pbst = 注意力头（band 监督）+ 读图器 R + 特权教师 / 蒸馏（T）+ 前向里的双曲线追踪层（S），再加后处理 fit（F）。
逐个模块加上去的链：ctxb（只加上下文）→ pbtr（R）→ pbt（R + T）/ pbsr（R + S）→ pbst（R + T + S）→ + F。
每个模块都看 band / box-mask / 不监督三个 arm，判断该模块的增益是否对 band 特异（交互项 = band 上的增益 − box-mask 上的增益）。
seed 与实验 16 相同；缺的格子（还没跑）跳过。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a  # noqa: E402

SETTINGS = [("数据集 1 新标注，pipe（seed 0–9）", "ds1", "d1_s224_", "pipe", a.S0, a.R12),
            ("数据集 2（seed 10–19）", "ds2", "c_", None, a.S1, a.R16),
            ("数据集 1 旧标注（seed 10–19）", "ds1old", "d1old_", None, a.S1, a.R16),
            ("数据集 1 新标注，全部类别（另报）", "ds1", "d1_s224_", None, a.S0, a.R12)]
OFF = ("off_none", "off_band", "off_band_fitbox", "off_boxmask", "off_boxmask_fitbox")
STAGES = [("pbtr", "R"), ("pbt", "R + T"), ("pbsr", "R + S"), ("pbst", "R + T + S")]
ARMS = [("band", "band"), ("boxmask", "box-mask"), ("unsup", "不监督")]


def key(m, arm, fit=False):
    return f"ba_{m}_{arm}" + ("_fitbox" if fit else "")


# 主表的行：(说明, key)
ROWS = [("无注意力", "off_none"), ("ctxb：只加上下文（无图）", "ba_ctxb_none"),
        ("论文原网络（band，concat）", "off_band"), ("论文主方法（band，concat）+ F", "off_band_fitbox"),
        ("旁路版 band（图不进检测头）", "ba_ctxbh_band"), ("旁路版 band + F", "ba_ctxbh_band_fitbox")]
for m, n in STAGES:
    for arm, an in ARMS:
        ROWS += [(f"{n}（{m}）{an}", key(m, arm)), (f"{n}（{m}）{an} + F", key(m, arm, True))]
    ROWS.append((f"{n}（{m}）band，推理时换均匀图", f"ba_{m}_band__uniform"))
NAME = dict((k, n) for n, k in ROWS)

G = lambda x, y: ("gain", x, y)  # noqa: E731
# 模块增益：(分组, 说明, A, B)，B − A；("gain", x, y) = y − x，用于交互项
PAIRS = [("对 baseline", "无注意力 → 只加上下文（无图）", "off_none", "ba_ctxb_none"),
         *[("对 baseline", f"无注意力 → {n}（{m}）band", "off_none", key(m, "band")) for m, n in STAGES],
         *[("用图", f"推理时用自己的图 vs 均匀图（{n}，band）", f"ba_{m}_band__uniform", key(m, "band")) for m, n in STAGES],
         ("读图", "R 对只加上下文（band）", "ba_ctxb_none", key("pbtr", "band")),
         ("读图", "R 对只加上下文（box-mask）", "ba_ctxb_none", key("pbtr", "boxmask")),
         ("读图", "推理时用自己的图 vs 均匀图（R，band）", "ba_pbtr_band__uniform", key("pbtr", "band"))]
for grp, desc, x, y in [("T", "加特权教师 / 蒸馏（无 S）", "pbtr", "pbt"), ("T", "加特权教师 / 蒸馏（有 S）", "pbsr", "pbst"),
                        ("S", "加追踪层（无 T）", "pbtr", "pbsr"), ("S", "加追踪层（有 T）", "pbt", "pbst")]:
    PAIRS += [(grp, f"{desc}，band", key(x, "band"), key(y, "band")),
              (grp, f"{desc}，box-mask", key(x, "boxmask"), key(y, "boxmask")),
              (grp, f"{desc}，交互（band 上 − box-mask 上）", G(key(x, "boxmask"), key(y, "boxmask")), G(key(x, "band"), key(y, "band")))]
for m, n in STAGES:
    PAIRS += [("F", f"加 fit（{n}），band", key(m, "band"), key(m, "band", True)),
              ("F", f"加 fit（{n}），交互（band 上 − box-mask 上）", G(key(m, "boxmask"), key(m, "boxmask", True)), G(key(m, "band"), key(m, "band", True)))]
for m, n in STAGES:
    PAIRS += [("band 特异", f"box-mask → band（{n}，网络）", key(m, "boxmask"), key(m, "band")),
              ("band 特异", f"box-mask → band（{n} + F）", key(m, "boxmask", True), key(m, "band", True)),
              ("band 特异", f"不监督 → band（{n} + F）", key(m, "unsup", True), key(m, "band", True))]
PAIRS += [("对照", "只加上下文 → R + T + S（band，网络）", "ba_ctxb_none", key("pbst", "band")),
          ("对照", "旁路版 band + F → R + T + S + F", "ba_ctxbh_band_fitbox", key("pbst", "band", True)),
          ("对照", "R + F（版本 A）→ R + T + S + F", key("pbtr", "band", True), key("pbst", "band", True)),
          ("对照", "论文主方法 + F → R + T + S + F", "off_band_fitbox", key("pbst", "band", True))]


def keys_of(p):
    return p[1:] if isinstance(p, tuple) else (p,)


def label(p):
    return f"[{NAME[p[2]]}] − [{NAME[p[1]]}]" if isinstance(p, tuple) else NAME[p]


def vals(R, p, s, m):
    if isinstance(p, tuple):
        return R[p[2]][s][m] - R[p[1]][s][m]
    return R[p][s][m]


def cls(ci, d=0.02):
    lo, hi = ci
    return "更好" if lo > 0 else "等价" if (lo > -d and hi < d) else "不劣" if lo > -d else "更差" if hi < 0 else "不确定"


def main():
    L = ["# 实验 17 第 6 轮消融：pbst band + fit 的收益来自哪个模块", "",
         "R = 读图器（MapReader + 融合）；T = 特权教师 + 检测感知蒸馏；S = 前向里固定的双曲线追踪扩框层；F = 后处理 fit（union + NMS，合并验证集选参）。",
         "F1 / AP50：5 折合并、合并验证集选阈值、IoU 0.5；Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负；δ = 0.02 分类。缺的格子未跑。", ""]
    for title, ds, pre, cat, seeds, offruns in SETTINGS:
        R = {}
        for _, k in ROWS:
            base = offruns if k in OFF else a.R16
            if all((base / ds / f"{pre}{k}" / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in seeds):
                R[k] = {s: a.seed_metrics(base, ds, pre + k, s, cat) for s in seeds}
        L += [f"## {title}", "", "| 组 | F1 | AP50 | P | R |", "|---|---|---|---|---|"]
        for n, k in ROWS:
            if k in R:
                mm = lambda m: np.mean([R[k][s][m] for s in seeds])  # noqa: E731
                L.append(f"| {n} | {mm('F1'):.3f} | {mm('AP50'):.3f} | {mm('P'):.3f} | {mm('R'):.3f} |")
        L += ["", "| 分组 | 比较 | ΔF1 [95% CI]，胜/负 | 分类 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|---|---|"]
        for grp, desc, x, y in PAIRS:
            if all(k in R for p in (x, y) for k in keys_of(p)):
                pf = a.paired([vals(R, x, s, "F1") for s in seeds], [vals(R, y, s, "F1") for s in seeds])
                pa = a.paired([vals(R, x, s, "AP50") for s in seeds], [vals(R, y, s, "AP50") for s in seeds])
                L.append(f"| {grp} | {desc} | {a.v2.cell(pf)} | {cls(pf['ci95'])} | {a.v2.cell(pa)} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "abl_pbst.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
