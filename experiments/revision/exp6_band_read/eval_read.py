"""实验 6 汇总：每个 seed 把 5 折合并（验证集合并选阈值，测试集 131 张、222 个目标），按 seed 配对。

    python eval_read.py            # → results/summary.md、summary.json

baseline 和现有的 fusion 两个 arm 用本机重训的同 seed run（exp5_signal_edit/models/ds2/），与读取 arm 同一张卡、同一数据顺序。
只统计 5 折齐全的 seed；每一对只用两边都有的 seed。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp1_basic"))
sys.path.insert(0, str(REV / "shared"))
from aggregate_cv import paired, pooled_metrics  # noqa: E402
from evaluate import box_iou, clip_box  # noqa: E402
import train_read as tr  # noqa: E402

LOCAL = REV / "exp5_signal_edit" / "models" / "ds2"
ARMS = {
    "baseline": LOCAL / "hbatbox_flipfix_none",
    "fusion_band": LOCAL / "hbatbox_flipfix_abs",
    "fusion_boxmask": LOCAL / "hbatbox_flipfix_boxmask",
    **{f"read_{s}": HERE / "runs" / "ds2" / f"read_{s}" for s in tr.SUPS},
}
LABEL = {"baseline": "baseline", "fusion_band": "现有 fusion（band）", "fusion_boxmask": "现有 fusion（box-mask）",
         "read_free": "读取，不监督", "read_box": "读取，监督框内网格", "read_boxarc": "读取，监督框反推的弧",
         "read_band": "读取，监督 band（本方法）", "read_oracle": "读取，给真实形状（上限）"}
PAIRS = [("baseline", "read_oracle"), ("baseline", "read_free"), ("baseline", "read_box"), ("baseline", "read_boxarc"),
         ("baseline", "read_band"), ("read_free", "read_band"), ("read_box", "read_band"), ("read_boxarc", "read_band"),
         ("fusion_band", "read_band")]
METRICS = [("F1", "F1"), ("AP50", "AP50"), ("P", "precision"), ("R", "recall"), ("R2_03", "R@2 IoU0.3"), ("R2_05", "R@2 IoU0.5"),
           ("clear", "recall clear"), ("medium", "recall medium"), ("weak", "recall weak")]
VIS = ("clear", "medium", "weak")

DATA = {f: REV / "shared" / "datasets" / f"ds2_f{f}_s100_hbatbox" for f in range(5)}
GT = {f: json.load(open(d / "gt_boxes.json", encoding="utf-8"))["test"] for f, d in DATA.items()}
ANN = json.load(open(json.load(open(DATA[0] / "manifest.json", encoding="utf-8"))["hbat_json"], encoding="utf-8"))


def visibility_of_boxes():
    out = {}
    for f in range(5):
        for stem, g in GT[f].items():
            objs = []
            for o in ANN.get(g.get("band_key"), []) if g.get("band_key") else []:
                o = tr.hbat.normalize_obj(o)
                if tr.hbat.has_band(o):
                    objs.append(tr.hbat.cap_span_to_bottom(o, (224, 224)))
            out[stem] = [o.get("visibility") if o else None for o in tr.band_of_boxes(g["boxes"], objs)]
    return out


VISIBILITY = visibility_of_boxes()


def matched(preds, gts, thr, k=None, conf=None):
    """greedy：分数降序，每个预测配最大 IoU 的未配 GT。返回每个 GT 是否命中。"""
    pr = sorted([clip_box(p, 224, 224) for p in preds if conf is None or p[4] >= conf], key=lambda p: -p[4])
    if k is not None:
        pr = pr[:k]
    used = [False] * len(gts)
    for p in pr:
        bi, bj = 0.0, -1
        for j, g in enumerate(gts):
            if not used[j]:
                v = box_iou(p, g)
                if v > bi:
                    bi, bj = v, j
        if bj >= 0 and bi >= thr:
            used[bj] = True
    return used


def seed_metrics(root, seed):
    dirs = {f: root / f"f{f}_seed{seed}" for f in range(5)}
    m = pooled_metrics(dirs)
    out = {"F1": m["test"]["F1"], "AP50": m["AP50"], "P": m["test"]["P"], "R": m["test"]["R"]}
    hit2_03 = hit2_05 = n = 0
    by = {v: [0, 0] for v in VIS}
    for f, d in dirs.items():
        P = json.load(open(d / "preds_test.json", encoding="utf-8"))
        for stem, g in GT[f].items():
            gts, pr = g["boxes"], P.get(stem, [])
            n += len(gts)
            hit2_03 += sum(matched(pr, gts, 0.3, k=2))
            hit2_05 += sum(matched(pr, gts, 0.5, k=2))
            for used, v in zip(matched(pr, gts, 0.5, conf=m["val_conf"]), VISIBILITY[stem]):
                if v in by:
                    by[v][0] += used; by[v][1] += 1
    out.update(R2_03=hit2_03 / n, R2_05=hit2_05 / n, **{v: h / max(t, 1) for v, (h, t) in by.items()})
    looks = [json.load(open(d / "run_info.json", encoding="utf-8")).get("looks_test") for d in dirs.values()]
    if all(looks):
        out["in_band"] = float(np.mean([x["frac_in_band"] for x in looks]))
        out["dist"] = float(np.mean([x["median_dist_px"] for x in looks]))
    return out, {v: t for v, (_, t) in by.items()}


def main():
    R, counts = {}, None
    for arm, root in ARMS.items():
        R[arm] = {}
        for s in range(10):
            if all((root / f"f{f}_seed{s}" / "metrics.json").exists() for f in range(5)):
                R[arm][s], counts = seed_metrics(root, s)
    arms = [a for a in ARMS if R[a]]
    new = sorted({s for a in arms if a.startswith("read_") for s in R[a]}) or sorted(R["baseline"])
    L = [f"# 实验 6：按 band 读特征（5 折合并，seed {new}；测试目标 222 个，其中 " +
         "、".join(f"{v} {counts[v]}" for v in VIS) + "）", "",
         "F1 / precision / recall / 分层 recall 用验证集选的阈值、IoU 0.5；R@2 = 每图取分数最高的 2 个框。", "",
         "| 方法 | n seeds | " + " | ".join(n for _, n in METRICS) + " | 取样点在 band 内 | 到弧距离 (px) |",
         "|---|" + "---|" * (len(METRICS) + 3)]
    for a in arms:
        seeds = [s for s in new if s in R[a]]
        if not seeds:
            continue
        vals = " | ".join(f"{np.mean([R[a][s][k] for s in seeds]):.3f}" for k, _ in METRICS)
        look = (f"{np.mean([R[a][s]['in_band'] for s in seeds]):.2f} | {np.mean([R[a][s]['dist'] for s in seeds]):.1f}"
                if "in_band" in R[a][seeds[0]] else "— | —")
        L.append(f"| {LABEL[a]} | {len(seeds)} | {vals} | {look} |")
    L += ["", "## 配对（B − A，均值，胜/平/负）", "", "| A → B | n | " + " | ".join(n for _, n in METRICS) + " |",
          "|---|" + "---|" * (len(METRICS) + 1)]
    J = {"per_seed": {a: R[a] for a in arms}, "pairs": {}}
    for a, b in PAIRS:
        seeds = sorted(set(R.get(a, {})) & set(R.get(b, {})) & set(new))
        if not seeds:
            continue
        cells = []
        J["pairs"][f"{a}:{b}"] = {}
        for k, _ in METRICS:
            p = paired([R[a][s][k] for s in seeds], [R[b][s][k] for s in seeds])
            J["pairs"][f"{a}:{b}"][k] = p
            cells.append(f"{p['delta_mean']:+.3f} ({p['wins']}/{p['ties']}/{p['losses']})")
        L.append(f"| {LABEL[a]} → {LABEL[b]} | {len(seeds)} | " + " | ".join(cells) + " |")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "summary.md").write_text(txt + "\n", encoding="utf-8")
    json.dump(J, open(HERE / "results" / "summary.json", "w", encoding="utf-8"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
