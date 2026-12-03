"""实验 16 补充：只加上下文的对照——读图器的提升来自 1 通道注意力图，还是只是多了一条支路（在 v2 工作副本里运行）。

    python ctx16.py            # → results/ctx16.md

ctx 的 run 没跑完也能跑、不用改：缺的标（缺），只跑完一部分 seed 的标出 seed 数，判断表标"数据不全"。
seed、run 位置、指标与 abl16.py 完全相同（直接复用 abl16 的 SETTINGS / seed_metrics）：
数据集 1 新标注 seed 0–9（off_* 来自实验 12，其余来自实验 16），数据集 2 / 数据集 1 旧标注 seed 10–19（全部来自实验 16）。
F1 / P / R：5 折合并、合并验证集选阈值、IoU 0.5；AP50 与阈值无关。Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。
判断规则（README.md 最后一节，开跑前定）：主 = 读图器 + band（网络）− ctxf 的 ΔF1；seed 齐且 CI 下界 > 0 → 成立，否则不成立；run 不齐 → 数据不全。
"""
from __future__ import annotations

import json
import time

import numpy as np

import abl16 as A

v2, paired, HERE, R16 = A.v2, A.paired, A.HERE, A.R16
PRIMARY = 3  # A.SETTINGS 的前 3 个是主判断设置；第 4 个（数据集 1 新标注全部类别）另报
SET_SHORT = ["数据集 1 新标注 pipe", "数据集 2", "数据集 1 旧标注", "数据集 1 新标注全部类别"]  # 与 A.SETTINGS 同序
OFF = ("off_none", "off_band", "off_band_fitbox")  # 数据集 1 新标注上这些来自实验 12
CTXF, CTXB, BAND = "ba_ctxf_none", "ba_ctxb_none", "ba_pbtr_band"
ROWS = [  # (key, 说明)
    ("off_none", "无注意力（baseline）"),
    (CTXB, "ctxb：bottleneck 上加通用上下文块（无 1 通道图）"),
    (CTXF, "ctxf：同一支路直接读 64 通道特征（无 1 通道图）"),
    ("ba_pbtr_unsup", "读图器 + 不监督的图"),
    ("ba_pbtr_boxmask", "读图器 + box-mask 监督"),
    ("ba_pbtr_boxarc", "读图器 + 伪 band 监督"),
    (BAND, "读图器 + band 监督（版本 A 网络）"),
    ("ba_pbtr_band__uniform", "↳ 推理时换成均匀图"),
    ("ba_pbtr_band__gt", "↳ 推理时换成真值图"),
    ("ba_pbtr_band_fitbox", "版本 A（读图器 + band + fit）"),
    ("off_band_fitbox", "论文主方法（原 concat + band + fit）"),
]
NAME = {k: d for k, d in ROWS}
SHORT = {"off_none": "无注意力", CTXB: "ctxb", CTXF: "ctxf", "ba_pbtr_unsup": "读图器 + 不监督", "ba_pbtr_boxmask": "读图器 + box-mask",
         "ba_pbtr_boxarc": "读图器 + 伪 band", BAND: "读图器 + band（网络）", "ba_pbtr_band_fitbox": "版本 A（+ fit）",
         "off_band_fitbox": "论文主方法（+ fit）"}
PAIRS = [  # (主 / 另报, A, B)
    ("主", CTXF, BAND),
    ("另报", CTXF, "ba_pbtr_unsup"),
    ("另报", CTXF, "ba_pbtr_boxmask"),
    ("另报", CTXF, "ba_pbtr_boxarc"),
    ("另报", CTXB, BAND),
    ("另报", CTXB, CTXF),
    ("另报", "off_none", CTXF),
    ("另报", "off_none", CTXB),
    ("另报", "off_none", BAND),
    ("另报", CTXF, "ba_pbtr_band_fitbox"),
    ("另报", CTXB, "ba_pbtr_band_fitbox"),
    ("另报", CTXF, "off_band_fitbox"),
]
GLANCE = ["off_none", CTXB, CTXF, "ba_pbtr_unsup", BAND, "ba_pbtr_band_fitbox"]


def base_of(k, off_runs):
    return off_runs if k in OFF else R16


def trained(k):
    """推理时换图 / fit 的 run 不另外训练，参数量取训练它的那个 run。"""
    k = k.split("__")[0]
    return k[: -len("_fitbox")] if k.endswith("_fitbox") else k


def load(ds, pre, cat, seeds, off_runs):
    """R[key] = {seed: 指标}，只收 5 折都有 preds_val / preds_test 且读得通的 seed（训练中途的 run 当缺）。"""
    R = {}
    for k, _ in ROWS:
        base = base_of(k, off_runs)
        R[k] = {}
        for s in seeds:
            rds = [base / ds / f"{pre}{k}" / f"f{f}_seed{s}" for f in range(5)]
            if not all((rd / "preds_val.json").exists() and (rd / "preds_test.json").exists() for rd in rds):
                continue
            try:
                R[k][s] = A.seed_metrics(base, ds, pre + k, s, cat)
            except (OSError, ValueError, KeyError):
                continue
    return R


def params(ds, pre, seeds, off_runs, k):
    t = trained(k)
    vals = set()
    for s in seeds:
        for f in range(5):
            p = base_of(t, off_runs) / ds / f"{pre}{t}" / f"f{f}_seed{s}" / "run_info.json"
            try:
                vals.add(round(float(json.load(open(p))["params_M"]), 3))
            except (OSError, ValueError, KeyError, TypeError):
                pass
    return " / ".join(f"{v:.3f}" for v in sorted(vals)) if vals else "（缺）"


def mean(R, k, m):
    return float(np.mean([R[k][s][m] for s in R[k]]))


def compare(R, a, b, seeds):
    """按 seed 配对；只用两边都有的 seed。返回 (n, {指标: paired 结果})，n < 2 时结果为 None。"""
    common = [s for s in seeds if s in R[a] and s in R[b]]
    if len(common) < 2:
        return len(common), None
    return len(common), {m: paired([R[a][s][m] for s in common], [R[b][s][m] for s in common]) for m in ("F1", "AP50", "P", "R")}


def verdict(R, seeds):
    """主规则：读图器 + band − ctxf 的 ΔF1。"""
    n, p = compare(R, CTXF, BAND, seeds)
    full = len(R[CTXF]) == len(seeds) and len(R[BAND]) == len(seeds)
    if not full:
        miss = [f"{SHORT[k]} 只有 {len(R[k])}/{len(seeds)} 个 seed" for k in (CTXF, BAND) if len(R[k]) < len(seeds)]
        return "数据不全", "；".join(miss), n, p
    lo, hi = p["F1"]["ci95"]
    if lo > 0:
        return "成立", "经过 1 通道图本身比同一支路直接读特征更好", n, p
    if hi < 0:
        return "不成立", "CI 整体 < 0：直接读特征反而更好", n, p
    return "不成立", "CI 含 0：网络层面的提升来自支路结构", n, p


def main():
    stamp = time.strftime("%Y-%m-%d %H:%M")
    data = []
    for i, (title, ds, pre, cat, seeds, off_runs) in enumerate(A.SETTINGS):
        R = load(ds, pre, cat, seeds, off_runs)
        data.append((i < PRIMARY, SET_SHORT[i], title, ds, pre, seeds, off_runs, R))

    L = ["# 实验 16 补充：只加上下文的对照——注意力图本身有没有用", "",
         f"（{stamp} 生成；ctx 的 run 没跑完时可重跑 `python ctx16.py`，不用改）", "",
         "**问题**：读图器的网络层面提升，是来自那 1 个通道的注意力图，还是只是多了一条大感受野的支路？",
         "**对照**（arm = none，无掩码监督，不能 fit）：**ctxf** 与读图器 + 不监督只差一处——去掉注意力头的 1×1（64→1）和 sigmoid，"
         "读图器第一层直接读 64 通道特征；**ctxb** 是 bottleneck 上的通用上下文块（1×1 256→32 + 同样三层空洞残差块，拼接后 1×1 融合）。",
         "**主规则（开跑前定）**：读图器 + band（网络直接输出）− ctxf 的 ΔF1，按 seed 配对；seed 齐且 95% CI 下界 > 0 → 成立"
         "（网络层面注意力图有用）；否则不成立（网络层面的提升来自支路结构，注意力图的作用只剩“内容可替换”（真值图）和 fit）；run 不齐 → 数据不全。", "",
         "## 判断（主规则，三个主设置）", "",
         "| 设置 | ctxf F1 | 读图器 + band F1 | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 | 判断 | 说明 |", "|---|---|---|---|---|---|---|"]
    tally = {}
    for prim, short, title, ds, pre, seeds, off_runs, R in data:
        if not prim:
            continue
        v, note, n, p = verdict(R, seeds)
        tally.setdefault(v, []).append(short)
        fa = f"{mean(R, CTXF, 'F1'):.3f}（{len(R[CTXF])}/{len(seeds)}）" if R[CTXF] else "（缺）"
        fb = f"{mean(R, BAND, 'F1'):.3f}（{len(R[BAND])}/{len(seeds)}）" if R[BAND] else "（缺）"
        if p is None:
            d1 = d2 = "（缺）"
        else:
            tag = "" if n == len(seeds) else f"（部分，n = {n}）"
            d1, d2 = v2.cell(p["F1"]) + tag, v2.cell(p["AP50"]) + tag
        L.append(f"| {title} | {fa} | {fb} | {d1} | {d2} | **{v}** | {note} |")
    L += ["", "结论：" + "；".join(f"{v}：{'、'.join(t)}" for v, t in tally.items()) + "。", ""]

    L += ["## F1 一览（网络直接输出，最后一列加 fit；括号里是 seed 数不满时的已有 seed 数）", "",
          "| 设置 | " + " | ".join(SHORT[k] for k in GLANCE) + " |", "|---" * (len(GLANCE) + 1) + "|"]
    for prim, short, title, ds, pre, seeds, off_runs, R in data:
        c = [f"{mean(R, k, 'F1'):.3f}" + ("" if len(R[k]) == len(seeds) else f"（{len(R[k])}）") if R[k] else "（缺）" for k in GLANCE]
        L.append(f"| {title} | " + " | ".join(c) + " |")
    L += ["", "seed 数不满时均值只在已有 seed 上算，不能和满 seed 的行直接比；配对比较只用两边都有的 seed（n 列）。", ""]

    for prim, short, title, ds, pre, seeds, off_runs, R in data:
        L += [f"## {title}", "", "| 行 | key | 参数 (M) | seed 数 | F1 | AP50 | P | R |", "|---|---|---|---|---|---|---|---|"]
        for k, desc in ROWS:
            n = len(R[k])
            vals = [f"{mean(R, k, m):.3f}" for m in ("F1", "AP50", "P", "R")] if n else ["（缺）"] * 4
            L.append(f"| {desc} | `{k}` | {params(ds, pre, seeds, off_runs, k)} | {n}/{len(seeds)} | " + " | ".join(vals) + " |")
        L += ["", "| 分组 | 比较（A → B，Δ = B − A） | n | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 | ΔP | ΔR |", "|---|---|---|---|---|---|---|"]
        for grp, a, b in PAIRS:
            n, p = compare(R, a, b, seeds)
            desc = f"{SHORT[a]} → {SHORT[b]}"
            if p is None:
                L.append(f"| {grp} | {desc} | {n}/{len(seeds)} | （缺） | | | |")
                continue
            nn = f"{n}/{len(seeds)}" + ("" if n == len(seeds) else "（部分）")
            L.append(f"| {grp} | {desc} | {nn} | {v2.cell(p['F1'])} | {v2.cell(p['AP50'])} | "
                     f"{p['P']['delta_mean']:+.3f} | {p['R']['delta_mean']:+.3f} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "ctx16.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
