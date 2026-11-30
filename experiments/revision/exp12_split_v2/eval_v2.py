"""实验 12 汇总（在工作副本里运行；5 折合并，按 seed 配对）。

    python eval_v2.py prefit --ds ds2 --seeds 0 1 2 3 4     # 拟合缓存（CPU），每台机器算自己训练的 seed
    python eval_v2.py build  --ds ds2                        # 合并验证集选参、写定框后的 run（需要 10 个 seed 的缓存都在）
    python eval_v2.py table                                   # → results/v2.md
ds ∈ ds2 / ds1 / ds1old。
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
for p in ("exp1_basic", "shared"):
    sys.path.insert(0, str(REV / p))
import evaluate as ev  # noqa: E402
import infer_bandbox as ib  # noqa: E402
from aggregate_cv import paired  # noqa: E402

RUNS, CACHE, DATA = HERE / "runs", HERE / "runs" / "cache", REV / "shared" / "datasets"
SETTINGS = [  # (标题, 数据集, 前缀, 类别)
    ("数据集 2，框中心正样本（论文原 baseline）", "ds2", "c_", None),
    ("数据集 2，框反推顶点正样本", "ds2", "t_", None),
    ("数据集 1，新标注，pipe", "ds1", "d1_s224_", "pipe"),
    ("数据集 1，新标注，rebar", "ds1", "d1_s224_", "rebar"),
    ("数据集 1，新标注，全部类别", "ds1", "d1_s224_", None),
    ("数据集 1，旧标注（全部 pipe）", "ds1old", "d1old_", None),
]
SOURCES = ("off_band", "off_boxmask", "nl_band", "bias_band", "bias_boxmask")
ROWS = [("off_none", "无 attention"), ("off_band", "原 band 融合"), ("off_boxmask", "原 box-mask 融合"),
        ("nl_none", "普通 Non-local（不用 band）"), ("nl_band", "原 band 融合 + 普通 Non-local"),
        ("bias_boxmask", "box-mask 当注意力权重"), ("bias_band", "band 当注意力权重"),
        ("off_boxmask_bandbox_nms", "box-mask 融合 + Voronoi"), ("off_boxmask_fitbox", "box-mask 融合 + fit"),
        ("off_band_bandbox_nms", "原 band 融合 + Voronoi"), ("off_band_fitbox", "原 band 融合 + fit（主方法）"),
        ("nl_band_fitbox", "原 band 融合 + 普通 Non-local + fit"),
        ("bias_boxmask_bandbox_nms", "box-mask 当注意力权重 + Voronoi"), ("bias_boxmask_fitbox", "box-mask 当注意力权重 + fit"),
        ("bias_band_bandbox_nms", "band 当注意力权重 + Voronoi"), ("bias_band_fitbox", "band 当注意力权重 + fit")]
NAME = dict(ROWS)
PAIRS = [("off_none", "off_band"), ("off_none", "off_band_fitbox"), ("off_boxmask_fitbox", "off_band_fitbox"),
         ("off_boxmask_bandbox_nms", "off_band_fitbox"), ("off_none", "nl_none"), ("off_none", "bias_band"), ("nl_none", "bias_band"),
         ("bias_boxmask", "bias_band"), ("off_none", "bias_band_fitbox"), ("off_band_fitbox", "bias_band_fitbox"),
         ("nl_band_fitbox", "bias_band_fitbox"), ("bias_boxmask_fitbox", "bias_band_fitbox")]
V1 = {  # v1 划分上的 F1（实验 1 / 7 / 9 / 11 的表），只作对照
    "c_": dict(off_none=.472, off_band=.496, off_boxmask=.504, nl_none=.503, nl_band=.532, bias_boxmask=.552, bias_band=.542,
               off_boxmask_bandbox_nms=.541, off_boxmask_fitbox=.499, off_band_fitbox=.585, nl_band_fitbox=.608,
               bias_boxmask_bandbox_nms=.574, bias_boxmask_fitbox=.536, bias_band_bandbox_nms=.599, bias_band_fitbox=.622),
    "t_": dict(off_none=.561, off_band=.562, off_boxmask=.573, nl_none=.579, nl_band=.591, bias_boxmask=.584, bias_band=.586,
               off_boxmask_bandbox_nms=.578, off_band_bandbox_nms=.602, off_band_fitbox=.579, nl_band_fitbox=.622,
               bias_boxmask_bandbox_nms=.599, bias_boxmask_fitbox=.528, bias_band_bandbox_nms=.622, bias_band_fitbox=.618),
    "d1_s224_pipe": dict(off_none=.375, off_band=.380, nl_none=.386, nl_band=.395, bias_boxmask=.397, bias_band=.390,
                         off_boxmask_bandbox_nms=.392, off_boxmask_fitbox=.382, off_band_bandbox_nms=.419, off_band_fitbox=.441,
                         nl_band_fitbox=.449, bias_boxmask_bandbox_nms=.380, bias_boxmask_fitbox=.386, bias_band_bandbox_nms=.420, bias_band_fitbox=.439),
    "d1old_": dict(off_none=.492, off_band=.485, off_boxmask=.468, nl_none=.495, nl_band=.513, bias_boxmask=.499, bias_band=.516,
                   off_boxmask_bandbox_nms=.478, off_boxmask_fitbox=.537, off_band_bandbox_nms=.538, off_band_fitbox=.578, nl_band_fitbox=.582,
                   bias_boxmask_bandbox_nms=.507, bias_boxmask_fitbox=.530, bias_band_bandbox_nms=.576, bias_band_fitbox=.598),
}
PREFIXES = {"ds2": ("c_", "t_"), "ds1": ("d1_s224_",), "ds1old": ("d1old_",)}


def patch(ds):
    ib.set_dataset("ds2" if ds == "ds2" else "ds1")      # 拟合的 slope 网格：数据集 1 用 ds1 的
    ib.DS = ds
    ib.HERE = REV
    ib.OUT = RUNS / f"bandbox_{ds}"
    ib.FIT_CACHE = CACHE / "fit"
    ib.run_dir = lambda exp, f, s: RUNS / ds / exp / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: CACHE / exp / f"f{f}_seed{s}"
    grid = ib.VARIANTS["hbatbox_flipfix_abs_fitbox"][1], ib.VARIANTS["hbatbox_flipfix_abs_bandbox_nms"][1]
    variants = []
    for pre in PREFIXES[ds]:
        for src in SOURCES:
            for kind, g in zip(("fitbox", "bandbox_nms"), grid):
                ib.VARIANTS[f"{pre}{src}_{kind}"] = (pre + src, g)
                variants.append(f"{pre}{src}_{kind}")
    return variants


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


_GT = {}


def gt(ds, f):
    if (ds, f) not in _GT:
        _GT[(ds, f)] = json.load(open(DATA / f"{ds}_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))
    return _GT[(ds, f)]


def seed_metrics(ds, exp, seed, cat):
    """阈值在合并验证集上（全部类别一起）选；测试集按类别筛。"""
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        rd = RUNS / ds / exp / f"f{f}_seed{seed}"
        g = gt(ds, f)
        a, b, n = ev.collect(json.load(open(rd / "preds_val.json")), g["val"]); sv.append(a); tv.append(b); nv += n
        test = g["test"] if cat is None else {s: r for s, r in g["test"].items() if r.get("category") == cat}
        a, b, n = ev.collect(json.load(open(rd / "preds_test.json")), test); st.append(a); tt.append(b); nt += n
    conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    return {"F1": ev.prf_at(st, tt, nt, conf)["F1"], "AP50": float(ev.ap50(st, tt, nt)), "n": nt}


def cell(p):
    return f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}"


def table():
    L = ["# 实验 12：v2 划分（不泄露）上的核心结果（5 折合并，10 seeds）", "",
         "F1 用合并验证集选的阈值、IoU 0.5；v1 列是原划分上的数（实验 1 / 7 / 9 / 11），测试集不同，只作对照。", ""]
    for title, ds, pre, cat in SETTINGS:
        R = {}
        for k, _ in ROWS:
            exp = pre + k
            if all((RUNS / ds / exp / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5) for s in range(10)):
                R[k] = [seed_metrics(ds, exp, s, cat) for s in range(10)]
        if not R:
            continue
        v1 = V1.get(pre + (cat or "") if pre == "d1_s224_" else pre, {})
        n = next(iter(R.values()))[0]["n"]
        L += [f"## {title}（测试目标 {n} 个）", "", "| 方法 | F1 v2 | AP50 v2 | F1 v1 |", "|---|---|---|---|"]
        for k, name in ROWS:
            if k in R:
                L.append(f"| {name} | {np.mean([x['F1'] for x in R[k]]):.3f} | {np.mean([x['AP50'] for x in R[k]]):.3f} | "
                         + (f"{v1[k]:.3f}" if k in v1 else "—") + " |")
        L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
        for a, b in PAIRS:
            if a in R and b in R:
                L.append(f"| {NAME[a]} → {NAME[b]} | " + " | ".join(
                    cell(paired([x[m] for x in R[a]], [x[m] for x in R[b]])) for m in ("F1", "AP50")) + " |")
        L.append("")
    for ds in ("ds2", "ds1", "ds1old"):
        p = RUNS / f"bandbox_{ds}" / "chosen.json"
        if p.exists():
            L += [f"### 选中的定框参数（{ds}）", "", "| 变体 | (t, s_seed, mode, NMS) | 验证 F1 |", "|---|---|---|"]
            L += [f"| {k} | {c['config']} | {c['val_F1_mean']:.3f} |" for k, c in sorted(json.load(open(p, encoding="utf-8")).items())]
            L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "v2.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prefit", "build", "table"])
    ap.add_argument("--ds", choices=["ds2", "ds1", "ds1old"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    a = ap.parse_args()
    {"prefit": lambda: prefit(a.ds, a.seeds), "build": lambda: build(a.ds), "table": table}[a.stage]()
