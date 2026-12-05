"""诊断：推理时 fit 的增益从哪里来（测试集，5 折合并，各自在合并验证集上选的分数阈值）。

diag_split.py 显示：以真值目标正样本格解码出的框作种子（= 训练时拟合损失看到的情形），fit 在测试集上从不把 IoU < 0.5 的框救过 0.5。
可推理时 band + fit 比网络直接输出 F1 高 0.1。这里对比 <exp>（网络直接输出）与 <exp>_fitbox：
  - TP / FP / FN 的变化
  - 新增命中的真值目标：fit 之前离它最近的原始检测（分数 ≥ fit 版本的阈值）IoU 多少、中心偏离真值中心几格（stride 8）、宽高比例
    —— 判断增益来自"峰值在目标中心、框大小不对"（训练时的情形）还是"峰值不在目标中心"

    python diag_fitgain.py --exps c_off_band c_fl_band --seeds 0 1 2 3 4   → results/diag_fitgain.md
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
import evaluate as ev  # noqa: E402
from diag_strata import box_iou, match_detail  # noqa: E402

RUNS, DATA, CACHE = HERE / "runs", REV / "shared" / "datasets_v2", HERE / "runs" / "cache"
FOLDS = range(5)


def load(exp, s, ph):
    preds, gts = {}, {}
    for f in FOLDS:
        g = json.load(open(DATA / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))[ph]
        preds.update(ev.clip_preds(json.load(open(RUNS / "ds2" / exp / f"f{f}_seed{s}" / f"preds_{ph}.json")), g)); gts.update(g)
    return preds, gts


def conf_of(exp, s):
    sc, tp, n = [], [], 0
    for f in FOLDS:
        g = json.load(open(DATA / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))["val"]
        a, b, k = ev.collect(json.load(open(RUNS / "ds2" / exp / f"f{f}_seed{s}" / "preds_val.json")), g); sc.append(a); tp.append(b); n += k
    return ev.select_conf(np.concatenate(sc), np.concatenate(tp), n)[0]


def raw_dets(exp, s):
    out, scale = {}, {}
    for f in FOLDS:
        cd = CACHE / exp / f"f{f}_seed{s}"
        out.update(json.load(open(cd / "dets_test.json")))
        scale.update({k: v["scale"] for k, v in json.load(open(cd / "meta_test.json")).items()})
    return out, scale


def describe(det, g, sc):
    """det / g 原图坐标；sc = (sx, sy) 原图 → 网络输入。返回 (IoU, 中心偏离格数 dx, dy, 宽比, 高比)。"""
    sx, sy = sc
    cdx = ((det[0] + det[2]) - (g[0] + g[2])) / 2 * sx / 8
    cdy = ((det[1] + det[3]) - (g[1] + g[3])) / 2 * sy / 8
    return box_iou(det, g), cdx, cdy, (det[2] - det[0]) / max(g[2] - g[0], 1e-6), (det[3] - det[1]) / max(g[3] - g[1], 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["c_off_band", "c_fl_band"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    L = ["# 诊断：推理时 fit 的增益从哪里来（测试集，5 折合并）", "",
         "网络直接输出与 + fit 各用自己在合并验证集上选的分数阈值。\"新增命中\" = + fit 后匹配上、网络直接输出没匹配上的真值目标；"
         "对每个新增命中，取 fit 之前（原始检测，分数 ≥ + fit 的阈值）与它 IoU 最大的那个检测，看它为什么之前没命中。"
         "中心偏离以 stride 8 的格为单位（网络输入坐标）；训练时拟合损失的种子框中心偏离 ≤ 0.5 格。", ""]
    summary, rows = [], []
    for exp in a.exps:
        tot = {k: 0 for k in ("tp0", "fp0", "tp1", "fp1", "gain", "lost", "n")}
        for s in a.seeds:
            c0, c1 = conf_of(exp, s), conf_of(exp + "_fitbox", s)
            p0, gts = load(exp, s, "test"); p1, _ = load(exp + "_fitbox", s, "test")
            dets, scale = raw_dets(exp, s)
            dets = ev.clip_preds(dets, gts)
            for stem, item in gts.items():
                gb = item["boxes"]
                m0, _, fp0, _ = match_detail(p0.get(stem, []), gb, c0)
                m1, _, fp1, _ = match_detail(p1.get(stem, []), gb, c1)
                tot["fp0"] += fp0; tot["fp1"] += fp1; tot["n"] += len(gb)
                for j, g in enumerate(gb):
                    tot["tp0"] += m0[j] is not None; tot["tp1"] += m1[j] is not None
                    if (m0[j] is None) != (m1[j] is None):
                        kind = "gain" if m1[j] is not None else "lost"
                        tot[kind] += 1
                        kept = [d for d in dets.get(stem, []) if d[4] >= min(c0, c1)]
                        best = max(kept, key=lambda d: box_iou(d, g), default=None)
                        rows.append((exp, s, kind, stem, j) + (describe(best, g, scale[stem]) if best else (0.0, np.nan, np.nan, np.nan, np.nan)))
        k = len(a.seeds)
        summary.append(f"| {exp} | {tot['tp0'] / k:.1f} → {tot['tp1'] / k:.1f} | {tot['fp0'] / k:.1f} → {tot['fp1'] / k:.1f} | "
                       f"{tot['gain'] / k:.1f} / {tot['lost'] / k:.1f} |")
    L += ["| 组 | TP（每个 seed 平均） | FP | 新增 / 丢失命中 |", "|---|---|---|---|"] + summary + [""]
    L += ["## 新增 / 丢失命中的目标：fit 之前最近的原始检测", "",
          "| 组 | 类别 | 个数（5 seeds 合计） | IoU 中位数 | IoU < 0.3 的比例 | 中心偏离 ≤ 0.5 格的比例 | |dx| 中位数（格） | |dy| 中位数（格） | 宽比中位数 | 高比中位数 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for exp in a.exps:
        for kind in ("gain", "lost"):
            r = np.array([x[5:] for x in rows if x[0] == exp and x[2] == kind], dtype=float)
            if not len(r):
                continue
            near = np.mean((np.abs(r[:, 1]) <= 0.5) & (np.abs(r[:, 2]) <= 0.5))
            L.append(f"| {exp} | {'新增' if kind == 'gain' else '丢失'} | {len(r)} | {np.nanmedian(r[:, 0]):.2f} | {np.mean(r[:, 0] < 0.3):.2f} | {near:.2f} | "
                     f"{np.nanmedian(np.abs(r[:, 1])):.2f} | {np.nanmedian(np.abs(r[:, 2])):.2f} | {np.nanmedian(r[:, 3]):.2f} | {np.nanmedian(r[:, 4]):.2f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "diag_fitgain.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump([list(map(lambda v: v if not isinstance(v, float) or np.isfinite(v) else None, x)) for x in rows],
              open(HERE / "results" / "diag_fitgain.json", "w"), indent=0)
    print("\n".join(L))


if __name__ == "__main__":
    main()
