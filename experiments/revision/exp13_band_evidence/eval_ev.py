"""实验 13 汇总（在 v2 工作副本里运行；5 折合并，按 seed 配对；参照组来自实验 12 的 run）。

    python eval_ev.py prefit --ds ds2 --seeds 0 1 2 3 4
    python eval_ev.py build --ds ds2
    python eval_ev.py table          # → results/ev.md
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Process
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp12_split_v2"):
    sys.path.insert(0, str(REV / p))
import infer_bandbox as ib  # noqa: E402
import eval_v2 as v2  # noqa: E402
from aggregate_cv import paired  # noqa: E402

RUNS, CACHE, REF = HERE / "runs", HERE / "runs" / "cache", REV / "exp12_split_v2" / "runs"
SOURCES = ("ev_band", "ev_boxmask", "lw_band", "lw_boxmask")
PREFIXES = {"ds2": ("c_", "t_"), "ds1": ("d1_s224_",)}
SETTINGS = [s for s in v2.SETTINGS if s[2] in ("c_", "t_", "d1_s224_")]
REF_KEYS = ("off_none", "off_band", "off_boxmask", "nl_none", "nl_band", "bias_band", "off_band_fitbox", "bias_band_fitbox",
            "off_boxmask_bandbox_nms", "off_boxmask_fitbox")
ROWS = [("off_none", "无 attention（实验 12）"), ("off_band", "原 band 融合（实验 12）"), ("off_boxmask", "原 box-mask 融合（实验 12）"),
        ("nl_none", "普通 Non-local（实验 12）"), ("bias_band", "band 配 Non-local（实验 12）"),
        ("ev_plain", "① 无注意力头 + 依据约束"), ("ev_boxmask", "① box-mask 融合 + 依据约束（框）"), ("ev_band", "① 原 band 融合 + 依据约束"),
        ("lw_plain", "② 普通局部平均"), ("lw_boxmask", "② box-mask 加权局部注意力"), ("lw_band", "② band 加权局部注意力"),
        ("off_boxmask_bandbox_nms", "box-mask 融合 + Voronoi（实验 12）"), ("off_boxmask_fitbox", "box-mask 融合 + fit（实验 12）"),
        ("off_band_fitbox", "原 band 融合 + fit（主方法，实验 12）"), ("bias_band_fitbox", "band 配 Non-local + fit（实验 12）"),
        ("ev_boxmask_fitbox", "① box-mask + fit"), ("ev_band_fitbox", "① band + fit"),
        ("lw_boxmask_fitbox", "② box-mask + fit"), ("lw_band_fitbox", "② band + fit"),
        ("ev_band_bandbox_nms", "① band + Voronoi"), ("lw_band_bandbox_nms", "② band + Voronoi")]
NAME = dict(ROWS)
PAIRS = [("off_band", "ev_band"), ("off_none", "ev_plain"), ("off_boxmask", "ev_boxmask"), ("ev_boxmask", "ev_band"), ("off_none", "ev_band"),
         ("off_band", "lw_band"), ("lw_plain", "lw_band"), ("lw_boxmask", "lw_band"), ("off_none", "lw_band"), ("nl_none", "lw_band"),
         ("bias_band", "lw_band"),
         ("off_band_fitbox", "ev_band_fitbox"), ("off_band_fitbox", "lw_band_fitbox"), ("ev_boxmask_fitbox", "ev_band_fitbox"),
         ("lw_boxmask_fitbox", "lw_band_fitbox"), ("off_none", "ev_band_fitbox"), ("off_none", "lw_band_fitbox"),
         ("bias_band_fitbox", "ev_band_fitbox"), ("bias_band_fitbox", "lw_band_fitbox")]


def root(ds, pre, key):
    return (REF if key in REF_KEYS else RUNS) / ds / (pre + key)


def patch(ds):
    ib.set_dataset("ds2" if ds == "ds2" else "ds1")
    ib.DS = ds
    ib.HERE = REV
    ib.OUT = RUNS / f"bandbox_{ds}"
    ib.FIT_CACHE = CACHE / "fit"
    ib.run_dir = lambda exp, f, s: RUNS / ds / exp / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: CACHE / exp / f"f{f}_seed{s}"
    grid = ib.VARIANTS["hbatbox_flipfix_abs_fitbox"][1], ib.VARIANTS["hbatbox_flipfix_abs_bandbox_nms"][1]
    out = []
    for pre in PREFIXES[ds]:
        for src in SOURCES:
            for kind, g in zip(("fitbox", "bandbox_nms"), grid):
                ib.VARIANTS[f"{pre}{src}_{kind}"] = (pre + src, g)
                out.append(f"{pre}{src}_{kind}")
    return out


def prefit(ds, seeds):
    variants = patch(ds)
    ib.SEEDS = list(seeds)
    ib.prefit(variants, jobs=30)


def build(ds):
    variants = patch(ds)
    ps = [Process(target=ib.build, args=([v],)) for v in variants]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    print("build done", flush=True)


def evidence(d, seed):
    """一个 seed 的 5 折：own_band 按目标数加权、union_out 按图数加权。"""
    rs = [json.load(open(d / f"f{f}_seed{seed}" / "evidence.json")) for f in range(5) if (d / f"f{f}_seed{seed}" / "evidence.json").exists()]
    if len(rs) < 5:
        return {}
    out = {}
    if all(r["own_band"] is not None for r in rs):
        out["own_band"] = sum(r["own_band"] * r["n_targets"] for r in rs) / sum(r["n_targets"] for r in rs)
    out["union_out"] = sum(r["union_out"] * r["n_images"] for r in rs) / sum(r["n_images"] for r in rs)
    return out


def table():
    v2.RUNS = None
    L = ["# 实验 13：让注意力落到 band 上（v2 划分，5 折合并，10 seeds）", "",
         "F1 用合并验证集选的阈值、IoU 0.5。own_band = 判断依据落在目标自己 band 上的占比（实验 10 的定义，只算数据集 2）；"
         "union_out = 本图正样本的依据落在 band 掩码以外的比例。", ""]
    for title, ds, pre, cat in SETTINGS:
        R = {}
        for key, _ in ROWS:
            d = root(ds, pre, key)
            if not all((d / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in range(10)):
                continue
            v2.RUNS = d.parent.parent
            R[key] = [dict(v2.seed_metrics(ds, d.name, s, cat), **evidence(d, s)) for s in range(10)]
        if not R:
            continue
        mets = [m for m in ("F1", "AP50", "own_band", "union_out") if any(m in x for r in R.values() for x in r)]
        L += [f"## {title}", "", "| 方法 | " + " | ".join(mets) + " |", "|---|" + "---|" * len(mets)]
        for key, name in ROWS:
            if key in R:
                L.append(f"| {name} | " + " | ".join(f"{np.mean([x[m] for x in R[key]]):.3f}" if all(m in x for x in R[key]) else "—" for m in mets) + " |")
        L += ["", "| 配对（B − A） | " + " | ".join(f"Δ{m} [95% CI]，胜/负" for m in mets) + " |", "|---|" + "---|" * len(mets)]
        for a, b in PAIRS:
            if a in R and b in R:
                cells = []
                for m in mets:
                    if all(m in x for x in R[a] + R[b]):
                        cells.append(v2.cell(paired([x[m] for x in R[a]], [x[m] for x in R[b]])))
                    else:
                        cells.append("—")
                L.append(f"| {NAME[a]} → {NAME[b]} | " + " | ".join(cells) + " |")
        L.append("")
    for ds in ("ds2", "ds1"):
        p = RUNS / f"bandbox_{ds}" / "chosen.json"
        if p.exists():
            L += [f"### 选中的定框参数（{ds}）", "", "| 变体 | (t, s_seed, mode, NMS) | 验证 F1 |", "|---|---|---|"]
            L += [f"| {k} | {c['config']} | {c['val_F1_mean']:.3f} |" for k, c in sorted(json.load(open(p, encoding="utf-8")).items())]
            L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "ev.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prefit", "build", "table"])
    ap.add_argument("--ds", choices=["ds2", "ds1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    a = ap.parse_args()
    {"prefit": lambda: prefit(a.ds, a.seeds), "build": lambda: build(a.ds), "table": table}[a.stage]()
