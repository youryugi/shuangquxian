"""实验 7 汇总：每个 seed 把 5 折合并（验证集合并选阈值，测试集 131 张、222 个目标），按 seed 配对。

    python eval_pos.py            # → results/summary.md

参照行用实验 1 的同 seed run（同一种卡），加同样的框 NMS（IoU 0.5）后评估，与本实验口径一致。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "shared"))
sys.path.insert(0, str(REV / "exp1_basic"))
import evaluate as ev  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from train_pos import nms  # noqa: E402

GT = [json.load(open(REV / "shared" / "datasets" / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8")) for f in range(5)]
CV = REV / "exp1_basic" / "runs_cv" / "ds2"
SEEDS = range(10)
# 名字 -> (run 根目录, 是否在这里补 NMS)
ARMS = {
    "现状（框中心）": (HERE / "runs" / "ds2" / "pos_center", False),
    "band 顶点": (HERE / "runs" / "ds2" / "pos_apex", False),
    "框反推顶点": (HERE / "runs" / "ds2" / "pos_boxtop", False),
    "band 全部格": (HERE / "runs" / "ds2" / "pos_band", False),
    "框反推弧": (HERE / "runs" / "ds2" / "pos_boxarc", False),
    "框内全部格": (HERE / "runs" / "ds2" / "pos_box", False),
    "参照：现有 fusion": (CV / "hbatbox_flipfix_abs", True),
    "参照：band + fit": (CV / "hbatbox_flipfix_abs_fitbox", False),
}
PAIRS = [("现状（框中心）", "band 顶点"), ("框反推顶点", "band 顶点"), ("现状（框中心）", "框反推顶点"),
         ("现状（框中心）", "band 全部格"), ("框反推弧", "band 全部格"), ("框内全部格", "band 全部格"),
         ("现状（框中心）", "框内全部格"), ("现状（框中心）", "框反推弧")]
METRICS = ["F1", "precision", "recall", "AP50", "R@2 IoU0.3", "R@2 IoU0.5"]


def top_hits(preds, gts, thr, k=2):
    used = set()
    for p in sorted(preds, key=lambda p: -p[4])[:k]:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j not in used and ev.box_iou(p, g) > best:
                best, bj = ev.box_iou(p, g), j
        if bj >= 0 and best >= thr:
            used.add(bj)
    return len(used)


def seed_metrics(root, seed, add_nms):
    val, test = [], [[], [], 0]
    vs, vt, vn = [], [], 0
    h3 = h5 = 0
    for f in range(5):
        d = root / f"f{f}_seed{seed}"
        pv = json.load(open(d / "preds_val.json", encoding="utf-8"))
        pt = json.load(open(d / "preds_test.json", encoding="utf-8"))
        if add_nms:
            pv, pt = ({k: nms(v) for k, v in p.items()} for p in (pv, pt))
        s, t, n = ev.collect(pv, GT[f]["val"]); vs.append(s); vt.append(t); vn += n
        s, t, n = ev.collect(pt, GT[f]["test"]); test[0].append(s); test[1].append(t); test[2] += n
        clipped = ev.clip_preds(pt, GT[f]["test"])
        for stem, g in GT[f]["test"].items():
            h3 += top_hits(clipped.get(stem, []), g["boxes"], 0.3)
            h5 += top_hits(clipped.get(stem, []), g["boxes"], 0.5)
    conf, _ = ev.select_conf(np.concatenate(vs), np.concatenate(vt), vn)
    s, t, n = np.concatenate(test[0]), np.concatenate(test[1]), test[2]
    r = ev.prf_at(s, t, n, conf)
    return {"F1": r["F1"], "precision": r["P"], "recall": r["R"], "AP50": ev.ap50(s, t, n), "R@2 IoU0.3": h3 / n, "R@2 IoU0.5": h5 / n}


def main():
    new = [s for s in SEEDS if all((HERE / "runs" / "ds2" / "pos_center" / f"f{f}_seed{s}" / "metrics.json").exists() for f in range(5))]
    R = {}
    for name, (root, add_nms) in ARMS.items():
        R[name] = {s: seed_metrics(root, s, add_nms) for s in new
                   if all((root / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5))}
    L = [f"# 实验 7：正样本位置（5 折合并，seed {new}）", "",
         "F1 / precision / recall 用验证集选的阈值、IoU 0.5；R@2 = 每图取分数最高的 2 个框。所有行都做了框 NMS（band + fit 自带去重）。", "",
         "| 方法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for name, r in R.items():
        if r:
            L.append(f"| {name} | " + " | ".join(f"{np.mean([x[m] for x in r.values()]):.3f}" for m in METRICS) + " |")
    L += ["", "## 配对（B − A，均值，胜/平/负）", "", "| A → B | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for a, b in PAIRS:
        seeds = sorted(set(R[a]) & set(R[b]))
        if not seeds:
            continue
        cells = []
        for m in METRICS:
            p = paired([R[a][s][m] for s in seeds], [R[b][s][m] for s in seeds])
            cells.append(f"{p['delta_mean']:+.3f} ({p['wins']}/{p['ties']}/{p['losses']})")
        L.append(f"| {a} → {b} | " + " | ".join(cells) + " |")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "summary.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
