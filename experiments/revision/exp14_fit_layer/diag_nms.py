"""对照：只对网络直接输出做 NMS（不 fit），能拿到 + fit 增益的多少。

diag_fitgain.py 显示 band + fit 的增益大部分是 FP 减少（同一条双曲线上的重复检测被 union 成相近的框后由 NMS 去掉）。
这里在同样的协议下（NMS 阈值 ∈ {0.3, 0.5, 0.7} 在合并验证 F1 上选，seed 均值最高的一个全部 seed 共用；分数阈值在合并验证集上选）
只做 NMS，与网络直接输出、+ fit 按 seed 配对。

    python diag_nms.py --seeds 0 1 2 3 4   → results/diag_nms.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared"):
    sys.path.insert(0, str(REV / p))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from infer_bandbox import nms  # noqa: E402

RUNS, DATA, CACHE = HERE / "runs", REV / "shared" / "datasets_v2", HERE / "runs" / "cache"
FOLDS = range(5)
GRID = (0.3, 0.5, 0.7)
_GT = {}


def gt(f):
    if f not in _GT:
        _GT[f] = json.load(open(DATA / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))
    return _GT[f]


def pooled(preds_by_fold, ph):
    sc, tp, n = [], [], 0
    for f in FOLDS:
        a, b, k = ev.collect(preds_by_fold[f], gt(f)[ph]); sc.append(a); tp.append(b); n += k
    return np.concatenate(sc), np.concatenate(tp), n


def f1_test(pv, pt):
    conf, _ = ev.select_conf(*pooled(pv, "val"))
    s, t, n = pooled(pt, "test")
    r = ev.prf_at(s, t, n, conf)
    return r["F1"], r["TP"], r["FP"], float(ev.ap50(s, t, n))


def from_runs(exp, s):
    return [{f: json.load(open(RUNS / "ds2" / exp / f"f{f}_seed{s}" / f"preds_{ph}.json")) for f in FOLDS} for ph in ("val", "test")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--exps", nargs="+", default=["c_off_none", "c_off_band", "c_off_boxmask", "c_fl_band", "c_fl_boxmask"])
    a = ap.parse_args()
    L = ["# 对照：只做 NMS（不 fit）", "",
         f"测试集 5 折合并，seed {a.seeds}；NMS 阈值 ∈ {GRID} 在合并验证 F1（seed 均值）上选。TP / FP 为每个 seed 的平均。", "",
         "| 组 | 网络直接输出 F1（TP / FP） | 只 NMS F1（TP / FP），选中阈值 | + fit F1（TP / FP） | Δ 只 NMS − 直接输出 | Δ + fit − 只 NMS |",
         "|---|---|---|---|---|---|"]
    for exp in a.exps:
        raw = {s: from_runs(exp, s) for s in a.seeds}
        val = {thr: np.mean([ev.select_conf(*pooled({f: {k: nms(v, thr) for k, v in raw[s][0][f].items()} for f in FOLDS}, "val"))[1]
                             for s in a.seeds]) for thr in GRID}
        thr = max(GRID, key=val.get)
        r0, r1, r2 = {}, {}, {}
        for s in a.seeds:
            pv, pt = raw[s]
            r0[s] = f1_test(pv, pt)
            r1[s] = f1_test(*[{f: {k: nms(v, thr) for k, v in p[f].items()} for f in FOLDS} for p in (pv, pt)])
            if (RUNS / "ds2" / (exp + "_fitbox")).exists():
                r2[s] = f1_test(*from_runs(exp + "_fitbox", s))
        m = lambda r, i: np.mean([v[i] for v in r.values()])  # noqa: E731
        d1 = paired([r0[s][0] for s in a.seeds], [r1[s][0] for s in a.seeds])
        cell = lambda p: f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}"  # noqa: E731
        if r2:
            d2 = paired([r1[s][0] for s in a.seeds], [r2[s][0] for s in a.seeds])
            fit_cell, d2_cell = f"{m(r2, 0):.3f}（{m(r2, 1):.0f} / {m(r2, 2):.0f}）", cell(d2)
        else:
            fit_cell = d2_cell = "—"
        L.append(f"| {exp} | {m(r0, 0):.3f}（{m(r0, 1):.0f} / {m(r0, 2):.0f}） | {m(r1, 0):.3f}（{m(r1, 1):.0f} / {m(r1, 2):.0f}），{thr} | "
                 f"{fit_cell} | {cell(d1)} | {d2_cell} |")
        print(L[-1], flush=True)
    (HERE / "results" / "diag_nms.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
