"""实验 9 在数据集 1 上的汇总：按全部 / pipe / rebar 报告（同 exp1_basic/dataset1/d1_eval.py 的口径），按 seed 配对。

    python eval_d1.py post     # bias 的 band / box-mask、原 band 融合 + Non-local 走数据集 1 的拟合定框和 Voronoi 定框（同网格、合并验证集选参）
    python eval_d1.py table    # → results/ds1.md
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Process
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp1_basic/dataset1"):
    sys.path.insert(0, str(REV / p))
import infer_bandbox as ib  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from d1_eval import CATS, exp_metrics  # noqa: E402

E1 = REV / "exp1_basic" / "runs_cv"
SRCS = ("d1_s224_bias_band", "d1_s224_bias_boxmask", "d1_s224_nl_band")
ROWS = [(E1, "d1_s224_none", "无 attention（baseline）"), (E1, "d1_s224_abs", "原 band 融合"),
        (E1, "d1_s224_boxmask_bandbox_nms", "原 box-mask 融合 + Voronoi 定框（box-mask 原最好做法）"),
        (E1, "d1_s224_abs_fitbox", "原 band 融合 + fit（现主方法）"),
        (HERE / "runs", "d1_s224_nl_none", "普通 Non-local（不用 band）"), (HERE / "runs", "d1_s224_nl_band", "原 band 融合 + 普通 Non-local"),
        (HERE / "runs", "d1_s224_bias_boxmask", "box-mask 当注意力权重"), (HERE / "runs", "d1_s224_bias_band", "band 当注意力权重"),
        (HERE / "runs", "d1_s224_bias_boxmask_bandbox_nms", "box-mask 当注意力权重 + Voronoi 定框"),
        (HERE / "runs", "d1_s224_bias_boxmask_fitbox", "box-mask 当注意力权重 + fit"),
        (HERE / "runs", "d1_s224_nl_band_fitbox", "原 band 融合 + 普通 Non-local + fit"),
        (HERE / "runs", "d1_s224_bias_band_bandbox_nms", "band 当注意力权重 + Voronoi 定框"),
        (HERE / "runs", "d1_s224_bias_band_fitbox", "band 当注意力权重 + fit")]
PAIRS = [("d1_s224_none", "d1_s224_bias_band"), ("d1_s224_nl_none", "d1_s224_bias_band"), ("d1_s224_abs", "d1_s224_bias_band"),
         ("d1_s224_nl_band", "d1_s224_bias_band"), ("d1_s224_bias_boxmask", "d1_s224_bias_band"),
         ("d1_s224_none", "d1_s224_bias_band_fitbox"), ("d1_s224_nl_none", "d1_s224_bias_band_fitbox"),
         ("d1_s224_abs_fitbox", "d1_s224_bias_band_fitbox"), ("d1_s224_nl_band_fitbox", "d1_s224_bias_band_fitbox"),
         ("d1_s224_bias_boxmask_fitbox", "d1_s224_bias_band_fitbox"), ("d1_s224_bias_boxmask_bandbox_nms", "d1_s224_bias_band_fitbox"),
         ("d1_s224_bias_band", "d1_s224_bias_band_fitbox")]


def post():
    ib.set_dataset("ds1")
    ib.HERE = REV
    ib.OUT = HERE / "runs" / "bandbox_ds1"
    ib.FIT_CACHE = HERE / "runs" / "cache" / "fit"
    ib.run_dir = lambda exp, f, s: HERE / "runs" / "ds1" / exp / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: HERE / "runs" / "cache" / exp / f"f{f}_seed{s}"
    variants = []
    for src in SRCS:
        for kind in ("fitbox", "bandbox_nms"):
            ib.VARIANTS[f"{src}_{kind}"] = (src, ib.VARIANTS[f"d1_s224_abs_{kind}"][1])
            variants.append(f"{src}_{kind}")
    ib.prefit(variants, jobs=28)
    ps = [Process(target=ib.build, args=([v],)) for v in variants]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]


def table():
    R = {exp: exp_metrics(root, exp) for root, exp, _ in ROWS}
    name = {exp: label for _, exp, label in ROWS}
    L = ["# 实验 9 在数据集 1 上（s224，框中心正样本，5 折合并，10 seeds）", "",
         "阈值在 5 折合并验证集上全部类别一起选；测试 F1 / AP50 按全部、pipe、rebar 分别报告。", "",
         "| 方法 | seeds | F1 pipe | F1 rebar | F1 全部 | AP50 pipe | AP50 rebar | AP50 全部 |", "|---|---|---|---|---|---|---|---|"]
    for _, exp, label in ROWS:
        r = R[exp]
        if r:
            g = lambda c, k: np.mean([x[c][k] for x in r.values()])   # noqa: E731
            L.append(f"| {label} | {len(r)} | {g('pipe', 'F1'):.3f} | {g('rebar', 'F1'):.3f} | {g('all', 'F1'):.3f} | "
                     f"{g('pipe', 'AP50'):.3f} | {g('rebar', 'AP50'):.3f} | {g('all', 'AP50'):.3f} |")
    L += ["", "| 配对（B − A） | 类别 | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|---|"]
    for a, b in PAIRS:
        seeds = sorted(set(R[a]) & set(R[b]))
        if not seeds:
            continue
        for c in ("pipe", "rebar", "all"):
            cells = []
            for m in ("F1", "AP50"):
                p = paired([R[a][s][c][m] for s in seeds], [R[b][s][c][m] for s in seeds])
                cells.append(f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}")
            L.append(f"| {name[a]} → {name[b]} | {c} | " + " | ".join(cells) + " |")
    p = HERE / "runs" / "bandbox_ds1" / "chosen.json"
    if p.exists():
        L += ["", "| 变体 | 选中的参数 | 验证 F1 |", "|---|---|---|"]
        L += [f"| {n} | {c['config']} | {c['val_F1_mean']:.3f} |" for n, c in sorted(json.load(open(p, encoding="utf-8")).items())]
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "ds1.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    {"post": post, "table": table}[sys.argv[1]]()
