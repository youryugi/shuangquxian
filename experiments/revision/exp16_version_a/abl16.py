"""实验 16 消融表（在 v2 工作副本里运行）：融合方式（原 concat / 读图器）× 监督（无 / 不监督 / box-mask / band）× 是否 fit。

    python abl16.py            # → results/ablation.md

seed 与实验 16 主判断相同：数据集 1 新标注 0–9（原 concat 各组来自实验 12），数据集 2 / 数据集 1 旧标注 10–19（全部来自实验 16）。
F1 / P / R：5 折合并、合并验证集选阈值、IoU 0.5；AP50 与阈值无关。Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp12_split_v2"))
import eval_v2 as v2  # noqa: E402
from aggregate_cv import paired  # noqa: E402

ev = v2.ev
R16 = HERE / "runs"
R12 = REV / "exp12_split_v2" / "runs"
S0, S1 = list(range(10)), list(range(10, 20))
# (标题, 数据集, 前缀, 类别, seeds, 原 concat 各组所在 runs)
SETTINGS = [
    ("数据集 1 新标注，pipe（seed 0–9）", "ds1", "d1_s224_", "pipe", S0, R12),
    ("数据集 2，框中心正样本（seed 10–19）", "ds2", "c_", None, S1, R16),
    ("数据集 1 旧标注（seed 10–19）", "ds1old", "d1old_", None, S1, R16),
    ("数据集 1 新标注，全部类别（seed 0–9，另报）", "ds1", "d1_s224_", None, S0, R12),
]
OFF = ("off_none", "off_band", "off_band_fitbox", "off_boxmask", "off_boxmask_fitbox")
# 表的行：(融合, 监督, 网络输出的 key, + fit 的 key)
ROWS = [
    ("—", "无注意力", "off_none", None),
    ("原 concat", "box-mask", "off_boxmask", "off_boxmask_fitbox"),
    ("原 concat", "band（论文原方法）", "off_band", "off_band_fitbox"),
    ("读图器", "不监督", "ba_pbtr_unsup", "ba_pbtr_unsup_fitbox"),
    ("读图器", "box-mask", "ba_pbtr_boxmask", "ba_pbtr_boxmask_fitbox"),
    ("读图器", "band（版本 A）", "ba_pbtr_band", "ba_pbtr_band_fitbox"),
    ("读图器", "band，推理时换成均匀图", "ba_pbtr_band__uniform", None),
]
KEYS = [k for r in ROWS for k in r[2:] if k]
# 配对比较：(分组, 说明, A, B)；A / B 是 key，或 ("gain", 网络 key, fit key) 表示 fit 带来的增益（用于交互项）
G = lambda net, fit: ("gain", net, fit)  # noqa: E731
PAIRS = [
    ("模块", "加 band 头（原 concat），不加 fit", "off_none", "off_band"),
    ("模块", "原 concat → 读图器（band，不加 fit）", "off_band", "ba_pbtr_band"),
    ("模块", "原 concat → 读图器（band，都加 fit）= 版本 A 对论文主方法", "off_band_fitbox", "ba_pbtr_band_fitbox"),
    ("模块", "fit（原 concat + band）", "off_band", "off_band_fitbox"),
    ("模块", "fit（读图器 + band）", "ba_pbtr_band", "ba_pbtr_band_fitbox"),
    ("模块", "推理时用自己的图 vs 均匀图（读图器 + band）", "ba_pbtr_band__uniform", "ba_pbtr_band"),
    ("监督", "box-mask → band（原 concat，不加 fit）", "off_boxmask", "off_band"),
    ("监督", "box-mask → band（原 concat，加 fit）", "off_boxmask_fitbox", "off_band_fitbox"),
    ("监督", "box-mask → band（读图器，不加 fit）", "ba_pbtr_boxmask", "ba_pbtr_band"),
    ("监督", "box-mask → band（读图器，加 fit）", "ba_pbtr_boxmask_fitbox", "ba_pbtr_band_fitbox"),
    ("监督", "不监督 → band（读图器，不加 fit）", "ba_pbtr_unsup", "ba_pbtr_band"),
    ("监督", "不监督 → band（读图器，加 fit）", "ba_pbtr_unsup_fitbox", "ba_pbtr_band_fitbox"),
    ("交互", "fit 的增益：读图器上 − 原 concat 上（band）", G("off_band", "off_band_fitbox"), G("ba_pbtr_band", "ba_pbtr_band_fitbox")),
    ("交互", "fit 的增益：band − box-mask（读图器）", G("ba_pbtr_boxmask", "ba_pbtr_boxmask_fitbox"), G("ba_pbtr_band", "ba_pbtr_band_fitbox")),
    ("交互", "fit 的增益：band − 不监督（读图器）", G("ba_pbtr_unsup", "ba_pbtr_unsup_fitbox"), G("ba_pbtr_band", "ba_pbtr_band_fitbox")),
    ("交互", "fit 的增益：band − box-mask（原 concat）", G("off_boxmask", "off_boxmask_fitbox"), G("off_band", "off_band_fitbox")),
]


def seed_metrics(base, ds, exp, seed, cat):
    """与 eval_v2.seed_metrics 相同（阈值在合并验证集上、全部类别一起选），另外返回 P / R。"""
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        rd = base / ds / exp / f"f{f}_seed{seed}"
        g = v2.gt(ds, f)
        a, b, n = ev.collect(json.load(open(rd / "preds_val.json")), g["val"]); sv.append(a); tv.append(b); nv += n
        test = g["test"] if cat is None else {s: r for s, r in g["test"].items() if r.get("category") == cat}
        a, b, n = ev.collect(json.load(open(rd / "preds_test.json")), test); st.append(a); tt.append(b); nt += n
    conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    m = ev.prf_at(st, tt, nt, conf)
    return {"F1": m["F1"], "P": m["P"], "R": m["R"], "AP50": float(ev.ap50(st, tt, nt))}


def load(ds, pre, cat, seeds, off_runs):
    R = {}
    for k in KEYS:
        base = off_runs if k in OFF else R16
        if all((base / ds / f"{pre}{k}" / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in seeds):
            R[k] = {s: seed_metrics(base, ds, pre + k, s, cat) for s in seeds}
    return R


def series(R, spec, m, seeds):
    if isinstance(spec, tuple):
        _, net, fit = spec
        return [R[fit][s][m] - R[net][s][m] for s in seeds]
    return [R[spec][s][m] for s in seeds]


def have(R, spec):
    return all(k in R for k in (spec[1:] if isinstance(spec, tuple) else (spec,)))


def main():
    L = ["# 实验 16 消融：读图器、band 监督、fit 各自贡献多少", "",
         "F1 / P / R：5 折合并、合并验证集选阈值、IoU 0.5；AP50 与阈值无关。Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。",
         "数据集 1 新标注的原 concat 各组来自实验 12（同 seed）；其余全部来自实验 16。", ""]
    for title, ds, pre, cat, seeds, off_runs in SETTINGS:
        R = load(ds, pre, cat, seeds, off_runs)
        if not R:
            continue
        mean = lambda k, m: np.mean([R[k][s][m] for s in seeds])  # noqa: E731
        L += [f"## {title}", "", "| 融合 | 监督 | 网络 F1 | 网络 AP50 | 网络 P / R | + fit F1 | + fit AP50 | + fit P / R |",
              "|---|---|---|---|---|---|---|---|"]
        for fu, sup, net, fit in ROWS:
            c = [fu, sup]
            for k in (net, fit):
                if k and k in R:
                    c += [f"{mean(k, 'F1'):.3f}", f"{mean(k, 'AP50'):.3f}", f"{mean(k, 'P'):.3f} / {mean(k, 'R'):.3f}"]
                else:
                    c += ["—"] * 3 if not k else ["（缺）"] * 3
            L.append("| " + " | ".join(c) + " |")
        L += ["", "| 分组 | 比较（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 | ΔP | ΔR |", "|---|---|---|---|---|---|"]
        for grp, desc, a, b in PAIRS:
            if not (have(R, a) and have(R, b)):
                L.append(f"| {grp} | {desc} | （缺） | | | |")
                continue
            cells = [v2.cell(paired(series(R, a, m, seeds), series(R, b, m, seeds))) for m in ("F1", "AP50")]
            dp = np.mean(series(R, b, "P", seeds)) - np.mean(series(R, a, "P", seeds))
            dr = np.mean(series(R, b, "R", seeds)) - np.mean(series(R, a, "R", seeds))
            L.append(f"| {grp} | {desc} | {cells[0]} | {cells[1]} | {dp:+.3f} | {dr:+.3f} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "ablation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
