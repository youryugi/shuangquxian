"""实验 15 汇总（在 v2 工作副本里运行）：5 折合并，按 seed 配对；参照组取实验 12 的 run。

    python eval_ba.py --methods orig vote ...  [--out results/round1.md] [--seeds 0 1 ...]

只用两边都齐了 5 折的 seed。判断规则见 README。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp12_split_v2"))
import eval_v2 as v2  # noqa: E402
from aggregate_cv import paired  # noqa: E402

RUNS = HERE / "runs"
REF = REV / "exp12_split_v2" / "runs"
SETTINGS = [("数据集 2（框中心正样本）", "ds2", "c_"), ("数据集 1 旧标注", "ds1old", "d1old_")]
REFS = {"off_none": "无 attention", "off_band": "原 band 融合", "off_boxmask": "原 box-mask 融合",
        "nl_none": "普通 Non-local", "bias_band": "band 当 Non-local 权重"}


def root(ds, name):
    """name：实验 12 的参照（off_none …）或实验 15 的 run 名（ba_<m>_<arm>[__消融]）。返回 (runs 根目录, 完整实验名)。"""
    return (REF, name) if name in REFS else (RUNS, name)


def complete(ds, base, exp, seeds):
    return [s for s in seeds if all((base / ds / exp / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5))]


def metrics(ds, pre, key, seeds, cat=None):
    base, name = root(ds, key)
    v2.RUNS = base
    return {s: v2.seed_metrics(ds, pre + name, s, cat) for s in seeds}


def cell(a, b, m):
    p = paired([a[s][m] for s in sorted(a)], [b[s][m] for s in sorted(a)])
    return p, v2.cell(p)


def method_block(title, ds, pre, meth, seeds_all):
    keys = [f"ba_{meth}_{arm}" for arm in ("band", "boxmask", "unsup", "none")]
    keys += [f"ba_{meth}_band__uniform", f"ba_{meth}_band__gt", f"ba_{meth}_boxmask__uniform", f"ba_{meth}_unsup__uniform"]
    have = {}
    for k in list(REFS) + keys:
        base, name = root(ds, k)
        s = complete(ds, base, pre + name, seeds_all)
        if s:
            have[k] = s
    band = f"ba_{meth}_band"
    if band not in have:
        return [], None
    seeds = have[band]
    R = {k: metrics(ds, pre, k, [s for s in seeds if s in have[k]]) for k in have}
    L = [f"### {meth} — {title}（{len(seeds)} seeds：{seeds}）", "", "| 组 | F1 | AP50 | n seeds |", "|---|---|---|---|"]
    for k in list(REFS) + keys:
        if k in R:
            nm = REFS.get(k, k.replace(f"ba_{meth}_", ""))
            L.append(f"| {nm} | {np.mean([x['F1'] for x in R[k].values()]):.3f} | {np.mean([x['AP50'] for x in R[k].values()]):.3f} | {len(R[k])} |")
    L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
    verdict = {}
    pairs = [("off_none", band, "beats_none"), (f"ba_{meth}_boxmask", band, "beats_boxmask"), (f"ba_{meth}_unsup", band, "beats_unsup"),
             (f"ba_{meth}_band__uniform", band, "uses_map"), ("off_band", band, "beats_orig"), ("bias_band", band, "vs_bias"),
             ("nl_none", band, "vs_nl"), (f"ba_{meth}_none", band, "beats_own_none"),
             (f"ba_{meth}_boxmask__uniform", f"ba_{meth}_boxmask", "boxmask_uses_map")]
    for a, b, tag in pairs:
        if a in R and b in R:
            common = sorted(set(R[a]) & set(R[b]))
            if len(common) < 3:
                continue
            A = {s: R[a][s] for s in common}; B = {s: R[b][s] for s in common}
            pf, cf = cell(A, B, "F1"); _, ca = cell(A, B, "AP50")
            verdict[tag] = (pf["delta_mean"], pf["ci95"][0], pf["ci95"][1], len(common))
            na = REFS.get(a, a.replace(f"ba_{meth}_", "")); nb = REFS.get(b, b.replace(f"ba_{meth}_", ""))
            L.append(f"| {na} → {nb} | {cf} | {ca} |")
    L.append("")
    return L, verdict


def judge(v):
    """开跑前定的规则（README）：band arm 同时显著好于 无 attention、同结构 box-mask、同结构 unsup，且推理时换成均匀图显著变差。"""
    need = ("beats_none", "beats_boxmask", "beats_unsup", "uses_map")
    if v is None or not all(k in v for k in need):
        return "数据不全"
    ok = {k: v[k][1] > 0 for k in need}
    return "过" if all(ok.values()) else "未过（" + "、".join(k for k in need if not ok[k]) + "）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--out", default="results/summary.md")
    a = ap.parse_args()
    L = ["# 实验 15 汇总（v2 划分，5 折合并，按 seed 配对；参照组 = 实验 12）", "",
         "过关 = band arm 的 ΔF1 置信区间同时整体 > 0：对无 attention、对同结构 box-mask、对同结构 unsup；且 band arm 对它自己"
         "推理时换成均匀注意力图（uniform）显著更好。两个数据集分别判断。", ""]
    summary = ["| 方法 | 数据集 | 结论 | ΔF1 对无 attention | 对 box-mask | 对 unsup | 对 uniform（依赖） | 对原 band 融合 |", "|---|---|---|---|---|---|---|---|"]
    blocks = []
    for meth in a.methods:
        for title, ds, pre in SETTINGS:
            Lb, v = method_block(title, ds, pre, meth, a.seeds)
            if not Lb:
                continue
            blocks += Lb
            f = lambda k: (f"{v[k][0]:+.3f} [{v[k][1]:+.3f}, {v[k][2]:+.3f}]" if v and k in v else "—")
            summary.append(f"| {meth} | {title} | {judge(v)} | {f('beats_none')} | {f('beats_boxmask')} | {f('beats_unsup')} | {f('uses_map')} | {f('beats_orig')} |")
    txt = "\n".join(L + ["## 总表", ""] + summary + ["", "## 各方法明细", ""] + blocks)
    out = HERE / a.out
    out.parent.mkdir(exist_ok=True)
    out.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
