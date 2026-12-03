"""实验 16 汇总（在 v2 工作副本里运行）。判断规则见 README。

    python eval16.py            # → results/a.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp12_split_v2"))
import eval_v2 as v2  # noqa: E402
from aggregate_cv import paired  # noqa: E402

R16 = HERE / "runs"
R15 = REV / "exp15_band_attention" / "runs"
R12 = REV / "exp12_split_v2" / "runs"
S0, S1 = list(range(10)), list(range(10, 20))
# (标题, 数据集, 前缀, 类别, seeds, 参照组所在 runs, 版本 A 所在 runs, 是否主设置)
SETTINGS = [
    ("数据集 1 新标注，pipe（seed 0–9）", "ds1", "d1_s224_", "pipe", S0, R12, R16, True),
    ("数据集 1 新标注，全部类别（seed 0–9，另报）", "ds1", "d1_s224_", None, S0, R12, R16, False),
    ("数据集 2，框中心正样本（seed 10–19）", "ds2", "c_", None, S1, R16, R16, True),
    ("数据集 1 旧标注（seed 10–19）", "ds1old", "d1old_", None, S1, R16, R16, True),
    ("数据集 2，seed 0–19 合并（另报）", "ds2", "c_", None, S0 + S1, None, None, False),
    ("数据集 1 旧标注，seed 0–19 合并（另报）", "ds1old", "d1old_", None, S0 + S1, None, None, False),
]
REFS = ("off_none", "off_band", "off_band_fitbox")
A = ("ba_pbtr_band", "ba_pbtr_boxmask", "ba_pbtr_unsup", "ba_pbtr_band__uniform", "ba_pbtr_band_fitbox", "ba_pbtr_boxmask_fitbox")
NAME = {"off_none": "无 attention", "off_band": "原 band 融合", "off_band_fitbox": "论文主方法（原 band 融合 + fit）",
        "ba_pbtr_band": "版本 A 网络（band）", "ba_pbtr_boxmask": "同结构 box-mask", "ba_pbtr_unsup": "同结构 unsup",
        "ba_pbtr_band__uniform": "版本 A 网络，推理时换成均匀图", "ba_pbtr_band_fitbox": "**版本 A（band + fit）**",
        "ba_pbtr_boxmask_fitbox": "同结构 box-mask + fit"}
PRIMARY = [("off_band_fitbox", "ba_pbtr_band_fitbox"), ("ba_pbtr_boxmask_fitbox", "ba_pbtr_band_fitbox")]
SECOND = [("off_none", "ba_pbtr_band_fitbox"), ("off_none", "ba_pbtr_band"), ("off_band", "ba_pbtr_band"), ("ba_pbtr_unsup", "ba_pbtr_band"),
          ("ba_pbtr_boxmask", "ba_pbtr_band"), ("ba_pbtr_band__uniform", "ba_pbtr_band")]


def base_for(key, seed, ref_runs, a_runs):
    """合并 seed 0–19 的设置：seed 0–9 的参照在实验 12、版本 A 在实验 15；10–19 都在实验 16。"""
    if ref_runs is None:
        if seed < 10:
            return R12 if key in REFS else R15
        return R16
    return ref_runs if key in REFS else a_runs


def metrics(ds, pre, key, seeds, cat, ref_runs, a_runs):
    out = {}
    for s in seeds:
        b = base_for(key, s, ref_runs, a_runs)
        if not all((b / ds / f"{pre}{key}" / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5)):
            continue
        v2.RUNS = b
        out[s] = v2.seed_metrics(ds, pre + key, s, cat)
    return out


def main():
    L = ["# 实验 16：版本 A 的预先登记复现", "",
         "F1 / AP50：5 折合并、合并验证集选阈值、IoU 0.5；Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。主判断见 README。", ""]
    verdicts = []
    for title, ds, pre, cat, seeds, rr, ar, primary in SETTINGS:
        R = {k: metrics(ds, pre, k, seeds, cat, rr, ar) for k in REFS + A}
        R = {k: v for k, v in R.items() if v}
        if not R:
            continue
        L += [f"## {title}", "", "| 组 | F1 | AP50 | n seeds |", "|---|---|---|---|"]
        for k in REFS + A:
            if k in R:
                L.append(f"| {NAME[k]} | {np.mean([x['F1'] for x in R[k].values()]):.3f} | {np.mean([x['AP50'] for x in R[k].values()]):.3f} | {len(R[k])} |")
        L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
        ok = []
        for i, (a, b) in enumerate(PRIMARY + SECOND):
            if a in R and b in R:
                common = sorted(set(R[a]) & set(R[b]))
                if len(common) < 3:
                    continue
                pf = paired([R[a][s]["F1"] for s in common], [R[b][s]["F1"] for s in common])
                pa = paired([R[a][s]["AP50"] for s in common], [R[b][s]["AP50"] for s in common])
                tag = "（主）" if i < len(PRIMARY) else ""
                L.append(f"| {NAME[a]} → {NAME[b]}{tag} | {v2.cell(pf)} | {v2.cell(pa)} |")
                if i < len(PRIMARY):
                    ok.append(pf["ci95"][0] > 0 and len(common) == len(seeds))
        L.append("")
        if primary:
            verdicts.append(f"| {title} | {'成立' if len(ok) == 2 and all(ok) else '不成立' if len(ok) == 2 else '数据不全'} |")
    L = L[:3] + ["## 判断", "", "| 设置 | 两条主比较都过 |", "|---|---|"] + verdicts + [""] + L[3:]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "a.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
