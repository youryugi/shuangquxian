"""实验 17 第 9 轮汇总：pbst 对无注意力 baseline，新 seed 30–39（在 v2 工作副本里运行）。python rep17.py → results/rep_pbst.md"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a  # noqa: E402

RS = HERE.parent / "exp16_version_a" / "runs_rep17"
SEEDS = list(range(30, 40))
SETTINGS = [("数据集 1 新标注，pipe", "ds1", "d1_s224_", "pipe"), ("数据集 2", "ds2", "c_", None), ("数据集 1 旧标注", "ds1old", "d1old_", None),
            ("数据集 1 新标注，全部类别（另报）", "ds1", "d1_s224_", None)]
ROWS = [("off_none", "无注意力 baseline"), ("ba_pbst_boxmask", "pbst box-mask"), ("ba_pbst_band", "pbst band"),
        ("ba_pbst_band__uniform", "pbst band，推理时换均匀图"), ("ba_pbst_band__gt", "pbst band，推理时换真值图")]
PAIRS = [("主", "off_none", "ba_pbst_band"), ("主", "ba_pbst_band__uniform", "ba_pbst_band"), ("次", "ba_pbst_boxmask", "ba_pbst_band"), ("次", "off_none", "ba_pbst_boxmask")]
NAME = dict(ROWS)


def main():
    L = ["# 实验 17 第 9 轮：pbst 对无注意力 baseline，新 seed 30–39", "",
         "网络直接输出，不加后处理。F1 / AP50：5 折合并、合并验证集选阈值、IoU 0.5；Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。", ""]
    for title, ds, pre, cat in SETTINGS:
        R = {}
        for k, _ in ROWS:
            if all((RS / ds / f"{pre}{k}" / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in SEEDS):
                R[k] = {s: a.seed_metrics(RS, ds, pre + k, s, cat) for s in SEEDS}
        L += [f"## {title}", "", "| 组 | F1 | AP50 | P | R |", "|---|---|---|---|---|"]
        for k, n in ROWS:
            if k in R:
                mm = lambda m: np.mean([R[k][s][m] for s in SEEDS])  # noqa: E731
                L.append(f"| {n} | {mm('F1'):.3f} | {mm('AP50'):.3f} | {mm('P'):.3f} | {mm('R'):.3f} |")
        L += ["", "| | 比较（A → B） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|---|"]
        for g, x, y in PAIRS:
            if x in R and y in R:
                pf = a.paired([R[x][s]["F1"] for s in SEEDS], [R[y][s]["F1"] for s in SEEDS])
                pa = a.paired([R[x][s]["AP50"] for s in SEEDS], [R[y][s]["AP50"] for s in SEEDS])
                L.append(f"| {g} | {NAME[x]} → {NAME[y]} | {a.v2.cell(pf)} | {a.v2.cell(pa)} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "rep_pbst.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
