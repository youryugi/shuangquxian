"""验证集阈值以上的误检分类：背景 / 重复框（目标已命中）/ 冲着未命中目标但框不准（IoU 0.3–0.5）/ 与未命中目标稍有重叠（0.1–0.3）。

    python diag_fp.py [datasets 目录，默认 shared/datasets]
"""
import json, sys
from pathlib import Path
import numpy as np
REV = Path(__file__).resolve().parents[1]
DS = Path(sys.argv[1]) if len(sys.argv) > 1 else REV / "shared" / "datasets"
sys.path.insert(0, str(REV / "shared")); sys.path.insert(0, str(REV / "exp1_basic")); sys.path.insert(0, str(REV / "exp0"))
from evaluate import box_iou, clip_box, collect, select_conf
import train_curve as tc
dsets = {f: tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "test") for f in range(5)}
GT = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}
root = {"curve_local": REV/"exp0/runs", "curve_hough": REV/"exp0/runs", "hbatbox_flipfix_none": REV/"exp1_basic/runs_cv", "hbatbox_flipfix_abs_fitbox": REV/"exp1_basic/runs_cv"}
for e in root:
    cat = np.zeros(4); ntp = 0
    for s in range(10):
        sv, tv, nv = [], [], 0
        for f in range(5):
            a, b, n = collect(json.load(open(root[e]/"ds2"/e/f"f{f}_seed{s}"/"preds_val.json")), GT[f]["val"]); sv.append(a); tv.append(b); nv += n
        conf, _ = select_conf(np.concatenate(sv), np.concatenate(tv), nv)
        for f in range(5):
            boxes = json.load(open(root[e]/"ds2"/e/f"f{f}_seed{s}"/"preds_test.json"))
            for stem in dsets[f].stems:
                cs = dsets[f].params[stem]; gb = [tc.curve_box(c["xv"], c["yv"], c["s"], c["w"], c["th"]) for c in cs]
                pr = sorted([b for b in boxes.get(stem, []) if b[4] >= conf], key=lambda b: -b[4])
                used = [False]*len(gb)
                for b in pr:
                    ious = [box_iou(clip_box(b[:4], 224, 224), g) if g is not None else 0 for g in gb]
                    cand = [(i, j) for j, i in enumerate(ious) if not used[j]]
                    bi, bj = max(cand) if cand else (0, -1)
                    if bi >= 0.5: used[bj] = True; ntp += 1; continue
                    mx = max(ious) if ious else 0; j = int(np.argmax(ious)) if ious else -1
                    if mx < 0.1: cat[0] += 1                      # 背景
                    elif used[j]: cat[1] += 1                     # 与已命中目标重叠：重复框
                    elif mx >= 0.3: cat[2] += 1                   # 冲着未命中目标去、但框不准（0.3–0.5）
                    else: cat[3] += 1                             # 与未命中目标稍有重叠（0.1–0.3）
    t = cat.sum()
    print(f"{e:30s} TP {ntp/10:.0f}  FP {t/10:.0f}: 背景 {cat[0]/t:.2f} | 重复(目标已命中) {cat[1]/t:.2f} | 未命中目标但框不准 IoU0.3-0.5 {cat[2]/t:.2f} | 未命中目标 IoU0.1-0.3 {cat[3]/t:.2f}")
