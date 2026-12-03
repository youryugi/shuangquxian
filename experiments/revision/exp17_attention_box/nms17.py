"""实验 17 诊断：只加 NMS（不拟合、不改框）能带来多少。python nms17.py → results/nms17.md
对每组的网络输出（val / test）做贪心 NMS（阈值 0.5），再按与 eval17 相同的方式算 F1（合并验证集选阈值）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a  # noqa: E402

sys.path.insert(0, str(HERE.parent / "exp1_basic"))
from evaluate import box_iou  # noqa: E402

v2, ev = a.v2, a.ev
THR = 0.5
SETTINGS = [("数据集 1 新标注，pipe", "ds1", "d1_s224_", "pipe", a.S0, a.R12),
            ("数据集 2", "ds2", "c_", None, a.S1, a.R16),
            ("数据集 1 旧标注", "ds1old", "d1old_", None, a.S1, a.R16)]
KEYS = sys.argv[1:] or ["off_none", "ba_ctxb_none", "ba_abx_band", "ba_abx_boxmask", "ba_abx_unsup", "ba_ctxbh_band", "ba_ctxbh_band_fitbox"]


def nms(dets, thr):
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(box_iou(d, k) <= thr for k in keep):
            keep.append(d)
    return keep


def metrics(base, ds, exp, seed, cat, thr):
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        rd = base / ds / exp / f"f{f}_seed{seed}"
        g = v2.gt(ds, f)
        pv = json.load(open(rd / "preds_val.json")); pt = json.load(open(rd / "preds_test.json"))
        if thr is not None:
            pv = {k: nms(d, thr) for k, d in pv.items()}; pt = {k: nms(d, thr) for k, d in pt.items()}
        x, y, n = ev.collect(pv, g["val"]); sv.append(x); tv.append(y); nv += n
        test = g["test"] if cat is None else {s: r for s, r in g["test"].items() if r.get("category") == cat}
        x, y, n = ev.collect(pt, test); st.append(x); tt.append(y); nt += n
    conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    m = ev.prf_at(st, tt, nt, conf)
    return m["F1"], m["P"], m["R"]


def main():
    L = ["# 只加 NMS 0.5 的效果（网络输出不改框）", ""]
    for title, ds, pre, cat, seeds, offruns in SETTINGS:
        L += [f"## {title}", "", "| 组 | F1 | + NMS 0.5 | Δ [95% CI] | P / R → P / R |", "|---|---|---|---|---|"]
        for k in KEYS:
            base = offruns if k.startswith("off_") else a.R16
            if not all((base / ds / f"{pre}{k}" / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in seeds):
                continue
            A = [metrics(base, ds, pre + k, s, cat, None) for s in seeds]
            B = [metrics(base, ds, pre + k, s, cat, THR) for s in seeds]
            p = a.paired([x[0] for x in A], [x[0] for x in B])
            m = lambda X, i: np.mean([x[i] for x in X])  # noqa: E731
            L.append(f"| {k} | {m(A, 0):.3f} | {m(B, 0):.3f} | {a.v2.cell(p)} | {m(A, 1):.3f} / {m(A, 2):.3f} → {m(B, 1):.3f} / {m(B, 2):.3f} |")
        L.append("")
    (HERE / "results" / "nms17.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
