"""固定预算下的 recall（AR@K 式）：每张图只取分数最高的 K 个检测，能找回多少已标注目标。不需要判断误检对错。

    python diag_recall_at_k.py [datasets 目录，默认 shared/datasets]
"""
import json, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parents[1]
DS = Path(sys.argv[1]) if len(sys.argv) > 1 else REV / "shared" / "datasets"
sys.path.insert(0, str(REV / "shared"))
from evaluate import box_iou, clip_box  # noqa

CURVE = ["curve_local", "curve_hough", "curve_boxgrid", "curve_hough_boxpseudo"]
REF = ["hbatbox_flipfix_none", "hbatbox_flipfix_abs", "hbatbox_flipfix_boxmask_bandbox_nms", "hbatbox_flipfix_abs_fitbox"]
root = {e: REV / "exp0/runs" for e in CURVE}; root.update({e: REV / "exp1_basic/runs_cv" for e in REF})
GT = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8"))["test"] for f in range(5)}
KS = [1, 2, 3, 5]; THR = [0.5, 0.3]


def recall_k(e, s, k, thr):
    hit = n = 0
    for f in range(5):
        P = json.load(open(root[e] / "ds2" / e / f"f{f}_seed{s}" / "preds_test.json"))
        for stem, g in GT[f].items():
            gts = g["boxes"]; n += len(gts)
            pr = sorted(P.get(stem, []), key=lambda b: -b[4])[:k]
            used = [False] * len(gts)
            for b in pr:
                cb = clip_box(b[:4], 224, 224)
                bi, bj = 0.0, -1
                for j, gb in enumerate(gts):
                    if not used[j]:
                        v = box_iou(cb, gb)
                        if v > bi: bi, bj = v, j
                if bi >= thr: used[bj] = True; hit += 1
    return hit / n


R = {(e, k, t): [recall_k(e, s, k, t) for s in range(10)] for e in CURVE + REF for k in KS for t in THR}
ng = [len(g["boxes"]) for f in range(5) for g in GT[f].values()]
out = [f"# 固定预算 recall：每图取分数最高的 K 个检测（10 seeds 平均；测试集 131 张、222 个目标，每图目标数 平均 {np.mean(ng):.2f}、最多 {max(ng)}）", ""]
for t in THR:
    out += [f"## IoU ≥ {t}", "", "| exp | " + " | ".join(f"R@{k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for e in CURVE + REF:
        out.append(f"| {e} | " + " | ".join(f"{np.mean(R[(e, k, t)]):.3f}" for k in KS) + " |")
    out.append("")


def pr(a, b):
    d = np.array(b) - np.array(a); rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] {int((d > 0).sum())}/{int((d == 0).sum())}/{int((d < 0).sum())}"


PAIRS = [("curve_local", "curve_hough"), ("curve_boxgrid", "curve_hough"), ("curve_hough_boxpseudo", "curve_hough"),
         ("hbatbox_flipfix_none", "curve_local"), ("hbatbox_flipfix_none", "hbatbox_flipfix_abs"),
         ("hbatbox_flipfix_boxmask_bandbox_nms", "curve_hough"), ("hbatbox_flipfix_abs_fitbox", "curve_hough")]
for t in THR:
    out += [f"## 配对（IoU ≥ {t}）", "", "| A → B | " + " | ".join(f"ΔR@{k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for a, b in PAIRS:
        out.append(f"| {a} → {b} | " + " | ".join(pr(R[(a, k, t)], R[(b, k, t)]) for k in KS) + " |")
    out.append("")
txt = "\n".join(out); print(txt)
(Path(__file__).parent / "results" / "r1_recall_at_k.md").write_text(txt + "\n", encoding="utf-8")
