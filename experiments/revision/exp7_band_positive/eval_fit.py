"""实验 7 第 2 步：改好的基线（框反推顶点做正样本）上走实验 1 同一套后处理，10 seeds。

    python eval_fit.py post      # 拟合缓存 + 在合并验证集上选参、写 run 目录（复用 exp1_basic/infer_bandbox.py，网格相同）
    python eval_fit.py table     # → results/fit.md

后处理代码、参数网格、选参口径与 hbatbox_flipfix_* 完全相同，只把读写路径换到本实验的 runs/ 下。
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Process
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp1_basic"))
sys.path.insert(0, str(REV / "shared"))
import infer_bandbox as ib  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from eval_pos import METRICS, seed_metrics  # noqa: E402

SRCS = ("pos_boxtop_abs", "pos_boxtop_boxmask")
KINDS = ("fitbox", "bandbox_nms")


def patch():
    ib.set_dataset("ds2")
    ib.HERE = HERE
    ib.RUNS = HERE / "runs" / "ds2"
    ib.CACHE = HERE / "runs" / "cache"
    ib.OUT = HERE / "runs" / "bandbox"
    ib.FIT_CACHE = ib.CACHE / "fit"
    for src in SRCS:
        for kind in KINDS:
            ib.VARIANTS[f"{src}_{kind}"] = (src, ib.VARIANTS[f"hbatbox_flipfix_abs_{kind}"][1])
    return [f"{s}_{k}" for s in SRCS for k in KINDS]


def post():
    variants = patch()
    ib.prefit(variants, jobs=28)
    ps = [Process(target=ib.build, args=([v],)) for v in variants]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]


CV = REV / "exp1_basic" / "runs_cv" / "ds2"
NEW = HERE / "runs" / "ds2"
ARMS = {
    "旧基线（框中心）": CV / "hbatbox_flipfix_none",
    "旧 fusion（band）": CV / "hbatbox_flipfix_abs",
    "旧 box-mask 最好做法": CV / "hbatbox_flipfix_boxmask_bandbox_nms",
    "旧 band + fit": CV / "hbatbox_flipfix_abs_fitbox",
    "新基线（框反推顶点）": NEW / "pos_boxtop",
    "新 fusion（band）": NEW / "pos_boxtop_abs",
    "新 fusion（box-mask）": NEW / "pos_boxtop_boxmask",
    "新 band + Voronoi": NEW / "pos_boxtop_abs_bandbox_nms",
    "新 box-mask + Voronoi": NEW / "pos_boxtop_boxmask_bandbox_nms",
    "新 box-mask + fit": NEW / "pos_boxtop_boxmask_fitbox",
    "新 band + fit": NEW / "pos_boxtop_abs_fitbox",
}
PAIRS = [("旧基线（框中心）", "新基线（框反推顶点）"), ("新基线（框反推顶点）", "新 fusion（band）"),
         ("新 fusion（box-mask）", "新 fusion（band）"), ("新基线（框反推顶点）", "新 band + fit"),
         ("新 box-mask + Voronoi", "新 band + fit"), ("新 box-mask + fit", "新 band + fit"),
         ("旧 band + fit", "新 band + fit"), ("旧基线（框中心）", "旧 band + fit")]


def table():
    R = {n: {s: seed_metrics(root, s, False) for s in range(10)} for n, root in ARMS.items()}
    L = ["# 实验 7 第 2 步：改好的基线上的拟合定框（5 折合并，10 seeds）", "",
         "F1 / precision / recall 用验证集选的阈值、IoU 0.5；R@2 = 每图取分数最高的 2 个框。“旧”行是实验 1 原有 run。", "",
         "| 方法 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for n, r in R.items():
        L.append(f"| {n} | " + " | ".join(f"{np.mean([x[m] for x in r.values()]):.3f}" for m in METRICS) + " |")
    L += ["", "## 配对（B − A）", "", "| A → B | ΔF1 [95% CI] | 胜/平/负 | ΔAP50 [95% CI] | 胜/平/负 |", "|---|---|---|---|---|"]
    for a, b in PAIRS:
        cells = []
        for m in ("F1", "AP50"):
            p = paired([R[a][s][m] for s in range(10)], [R[b][s][m] for s in range(10)])
            cells += [f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]", f"{p['wins']}/{p['ties']}/{p['losses']}"]
        L.append(f"| {a} → {b} | " + " | ".join(cells) + " |")
    chosen = json.load(open(HERE / "runs" / "bandbox" / "chosen.json", encoding="utf-8"))
    L += ["", "## 验证集选中的后处理参数", "", "| 变体 | 参数 (t, s_seed, mode, NMS) | 验证 F1 |", "|---|---|---|"]
    L += [f"| {k} | {v['config']} | {v['val_F1_mean']:.3f} |" for k, v in sorted(chosen.items())]
    txt = "\n".join(L)
    (HERE / "results" / "fit.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    {"post": post, "table": table}[sys.argv[1]]()
