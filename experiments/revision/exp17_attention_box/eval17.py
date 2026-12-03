"""实验 17 汇总（在 v2 工作副本里运行）：python eval17.py [方法名，默认 abx] → results/<方法名>.md"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a  # noqa: E402

M = sys.argv[1] if len(sys.argv) > 1 else "abx"
SETTINGS = [("数据集 1 新标注，pipe（seed 0–9）", "ds1", "d1_s224_", "pipe", a.S0, a.R12),
            ("数据集 2（seed 10–19）", "ds2", "c_", None, a.S1, a.R16),
            ("数据集 1 旧标注（seed 10–19）", "ds1old", "d1old_", None, a.S1, a.R16),
            ("数据集 1 新标注，全部类别（另报）", "ds1", "d1_s224_", None, a.S0, a.R12)]
REF = [] if M == "abx" else [("ba_abx_unsup", "abx 不监督"), ("ba_abx_boxmask", "abx box-mask"), ("ba_abx_band", "abx band")]
ROWS = [("off_none", "无注意力"), ("ba_ctxb_none", "ctxb（上下文块 + wh 回归头）"), *REF,
        (f"ba_{M}_unsup", f"{M} 不监督"), (f"ba_{M}_boxmask", f"{M} box-mask"), (f"ba_{M}_boxarc", f"{M} 伪 band"), (f"ba_{M}_band", f"{M} band"),
        (f"ba_{M}_band__uniform", f"{M} band，推理时换均匀图"), (f"ba_{M}_band__gt", f"{M} band，推理时换真值图"),
        (f"ba_{M}_unsup_fitbox", f"{M} 不监督 + fit"), (f"ba_{M}_boxmask_fitbox", f"{M} box-mask + fit"), (f"ba_{M}_band_fitbox", f"{M} band + fit"),
        (f"ba_{M}_band_bandbox_nms", f"{M} band + Voronoi"),
        ("ba_ctxbh_band", "旁路版 band（网络）"), ("ba_ctxbh_band_fitbox", "旁路版 band + fit"),
        ("ba_ctxbh_boxmask_fitbox", "旁路版 box-mask + fit"), ("ba_pbtr_boxmask_fitbox", "读图器 box-mask + fit"),
        ("ba_pbtr_band_fitbox", "版本 A（+ fit）"), ("off_band_fitbox", "论文主方法（+ fit）")]
PAIRS = [("ba_ctxb_none", f"ba_{M}_band"), ("ba_ctxb_none", f"ba_{M}_boxmask"), ("ba_ctxb_none", f"ba_{M}_unsup"),
         (f"ba_{M}_boxmask", f"ba_{M}_band"), (f"ba_{M}_unsup", f"ba_{M}_band"), (f"ba_{M}_boxarc", f"ba_{M}_band"),
         (f"ba_{M}_band__uniform", f"ba_{M}_band"), (f"ba_{M}_boxmask__uniform", f"ba_{M}_boxmask"),
         *[(k, k.replace("abx", M)) for k, _ in REF],
         (f"ba_{M}_band", f"ba_{M}_band_fitbox"), (f"ba_{M}_boxmask_fitbox", f"ba_{M}_band_fitbox"), (f"ba_{M}_unsup_fitbox", f"ba_{M}_band_fitbox"),
         ("ba_ctxbh_band_fitbox", f"ba_{M}_band"), ("ba_ctxbh_band_fitbox", f"ba_{M}_unsup"), ("ba_ctxbh_band_fitbox", f"ba_{M}_band_fitbox"),
         ("ba_ctxbh_boxmask_fitbox", f"ba_{M}_band"), ("ba_pbtr_boxmask_fitbox", f"ba_{M}_band"),
         ("ba_pbtr_band_fitbox", f"ba_{M}_band"), ("off_band_fitbox", f"ba_{M}_band"), ("off_band_fitbox", f"ba_{M}_band_fitbox")]
NAME = {**dict(ROWS), f"ba_{M}_boxmask__uniform": f"{M} box-mask，推理时换均匀图"}
OFF = ("off_none", "off_band_fitbox")


def cls(ci, d=0.02):
    lo, hi = ci
    return "更好" if lo > 0 else "等价" if (lo > -d and hi < d) else "不劣" if lo > -d else "更差" if hi < 0 else "不确定"


def main():
    L = [f"# 实验 17：{M}（框由注意力读出），网络直接输出", "", "F1 / AP50：5 折合并、合并验证集选阈值、IoU 0.5；Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负；δ = 0.02 分类。", ""]
    for title, ds, pre, cat, seeds, offruns in SETTINGS:
        R = {}
        for k in list(NAME):
            base = offruns if k in OFF else a.R16
            if all((base / ds / f"{pre}{k}" / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in seeds):
                R[k] = {s: a.seed_metrics(base, ds, pre + k, s, cat) for s in seeds}
        L += [f"## {title}", "", "| 组 | F1 | AP50 | P | R |", "|---|---|---|---|---|"]
        for k, n in ROWS:
            if k in R:
                mm = lambda m: np.mean([R[k][s][m] for s in seeds])  # noqa: E731
                L.append(f"| {n} | {mm('F1'):.3f} | {mm('AP50'):.3f} | {mm('P'):.3f} | {mm('R'):.3f} |")
        L += ["", "| 比较（A → B） | ΔF1 [95% CI]，胜/负 | 分类 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|---|"]
        for x, y in PAIRS:
            if x in R and y in R:
                pf = a.paired([R[x][s]["F1"] for s in seeds], [R[y][s]["F1"] for s in seeds])
                pa = a.paired([R[x][s]["AP50"] for s in seeds], [R[y][s]["AP50"] for s in seeds])
                L.append(f"| {NAME[x]} → {NAME[y]} | {a.v2.cell(pf)} | {cls(pf['ci95'])} | {a.v2.cell(pa)} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{M}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
