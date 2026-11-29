"""漏检诊断：漏掉的 GT 是"没有候选"、"有候选但分数低"、还是"候选位置偏"；以及 decode 的结构上限。"""
import json, math, sys
from pathlib import Path
import numpy as np

REV = Path(__file__).resolve().parents[1]
DS = Path(sys.argv[1]) if len(sys.argv) > 1 else REV / "shared" / "datasets"
sys.path.insert(0, str(REV / "shared")); sys.path.insert(0, str(REV / "exp1_basic")); sys.path.insert(0, str(REV / "exp0"))
from evaluate import box_iou, clip_box, collect, select_conf  # noqa
import train_curve as tc  # noqa

CURVE = ["curve_local", "curve_hough", "curve_hough_boxpseudo"]
REF = ["hbatbox_flipfix_none", "hbatbox_flipfix_abs_fitbox", "hbatbox_flipfix_boxmask_bandbox_nms"]
root = {e: REV / "exp0/runs" for e in CURVE}; root.update({e: REV / "exp1_basic/runs_cv" for e in REF})
dsets = {f: tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "test") for f in range(5)}
GT = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}


def gt_list(f, stem):
    cs = dsets[f].params[stem]
    return cs, [tc.curve_box(c["xv"], c["yv"], c["s"], c["w"], c["th"]) for c in cs]


def analyse(e, s):
    """每个 GT：贪心匹配(IoU≥0.5) 时匹配到它的预测分数（无 = -1）；所有预测里与它的最大 IoU；顶点最近距离（曲线 arm）。"""
    rows = []
    # 合并验证集选阈值（与主表同口径）
    sv, tv, nv = [], [], 0
    for f in range(5):
        a, b, n = collect(json.load(open(root[e] / "ds2" / e / f"f{f}_seed{s}" / "preds_val.json")), GT[f]["val"]); sv.append(a); tv.append(b); nv += n
    conf, _ = select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    for f in range(5):
        rd = root[e] / "ds2" / e / f"f{f}_seed{s}"
        boxes = json.load(open(rd / "preds_test.json"))
        curves = json.load(open(rd / "curves_test.json")) if (rd / "curves_test.json").exists() else None
        for stem in dsets[f].stems:
            cs, gb = gt_list(f, stem)
            pr = sorted(boxes.get(stem, []), key=lambda b: -b[4])
            used = [-1.0] * len(gb)
            for b in pr:
                bi, bj = 0.0, -1
                for j, g in enumerate(gb):
                    if used[j] < 0 and g is not None:
                        iou = box_iou(clip_box(b[:4], 224, 224), g)
                        if iou > bi:
                            bi, bj = iou, j
                if bi >= 0.5:
                    used[bj] = b[4]
            for j, (c, g) in enumerate(zip(cs, gb)):
                mx = max([box_iou(clip_box(b[:4], 224, 224), g) for b in pr] or [0.0])
                ad = None
                if curves is not None and c["src"] == "band":
                    ad = min([math.hypot(q[0] - c["xv"], q[1] - c["yv"]) for q in curves.get(stem, [])] or [1e9])
                rows.append(dict(score=used[j], maxiou=mx, apexd=ad, vis=c.get("visibility"), comp=c.get("completeness"),
                                 n_in_img=len(cs), npred=len(pr)))
    return rows, conf


def summ(rows, conf):
    n = len(rows)
    hit = np.mean([r["score"] >= conf for r in rows])
    low = np.mean([0 <= r["score"] < conf for r in rows])          # 有 IoU≥0.5 的候选，但分数低于阈值
    loc = np.mean([r["score"] < 0 and r["maxiou"] >= 0.3 for r in rows])   # 只有 0.3–0.5 的候选
    none_ = np.mean([r["score"] < 0 and r["maxiou"] < 0.3 for r in rows])  # 任何分数都没有像样的候选
    return hit, low, loc, none_


out = {}
for e in CURVE + REF:
    acc = []
    for s in range(10):
        rows, conf = analyse(e, s)
        acc.append((summ(rows, conf), rows, conf))
    out[e] = acc
    m = np.mean([a[0] for a in acc], 0)
    npred = np.mean([np.mean([r["npred"] for r in a[1]]) for a in acc])
    print(f"{e:40s} 命中 {m[0]:.3f} | 有候选但分数低 {m[1]:.3f} | 只有 IoU0.3–0.5 {m[2]:.3f} | 完全没有 {m[3]:.3f} | "
          f"阈值0 recall上限 {m[0] + m[1]:.3f} | 每图预测数 {npred:.0f}")

print("\n## 分层：阈值0 recall 上限（IoU≥0.5）与 val 阈值 recall")
for key, vals in [("vis", ["clear", "medium", "weak"]), ("comp", ["both", "single"])]:
    for v in vals:
        line = f"{key}={v:7s}"
        for e in CURVE + REF:
            rr = [[r for r in a[1] if r[key] == v] for a in out[e]]
            if not rr[0]:
                continue
            up = np.mean([np.mean([r["score"] >= 0 for r in x]) for x in rr])
            at = np.mean([np.mean([r["score"] >= a[2] for r in x]) for x, a in zip(rr, out[e])])
            line += f" | {e.replace('hbatbox_flipfix_', '')[:14]} {at:.2f}/{up:.2f}"
        print(line, f"(n={len(rr[0])})")

print("\n## 曲线 arm：'顶点找到了'（最近预测顶点 ≤ 10 px，不看阈值）但框 IoU < 0.5 的比例")
for e in CURVE:
    v = []
    for a in out[e]:
        rr = [r for r in a[1] if r["apexd"] is not None]
        v.append((np.mean([r["apexd"] <= 10 for r in rr]), np.mean([r["apexd"] <= 10 and r["score"] < 0 for r in rr])))
    print(f"{e}: 顶点 ≤10px 的 GT {np.mean([x[0] for x in v]):.3f}；其中框没匹配上 {np.mean([x[1] for x in v]):.3f}")

print("\n## decode 结构上限：测试 GT 顶点落进同一 / 相邻 8px 格子（3×3 峰值抑制）")
cnt, coll1, coll2, dmin = 0, 0, 0, []
for f in range(5):
    for stem in dsets[f].stems:
        cs = dsets[f].params[stem]
        cells = [(int(min(max(c["yv"], 0), 223.999) // 8), int(min(max(c["xv"], 0), 223.999) // 8)) for c in cs]
        for i, (ci, cj) in enumerate(cells):
            cnt += 1
            others = [max(abs(ci - di), abs(cj - dj)) for k, (di, dj) in enumerate(cells) if k != i]
            if others and min(others) <= 1: coll1 += 1
            if others and min(others) <= 2: coll2 += 1
            ds_ = [math.hypot(cs[i]["xv"] - c["xv"], cs[i]["yv"] - c["yv"]) for k, c in enumerate(cs) if k != i]
            if ds_: dmin.append(min(ds_))
print(f"GT {cnt}；有别的 GT 顶点在相邻格子内(≤1格) {coll1}，≤2格 {coll2}；同图最近顶点距离 px 分位数 10/25/50: {np.percentile(dmin, [10, 25, 50]).round(1)}")
