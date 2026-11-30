"""实验 11 汇总：数据集 1 + 旧标注（全部是 pipe），5 折合并，按 seed 配对。

    python eval_old.py post     # 带 attention 图的 arm 走拟合定框和 Voronoi 定框（数据集 1 的网格，合并验证集选参）
    python eval_old.py prefit [--srcs ...] [--reverse]   # 只算拟合缓存（CPU）；已有的跳过。另一台机器用 --reverse 从另一头算，缓存 rsync 合并
    python eval_old.py build    # 只做选参和写结果，全部变体同时跑（缓存要已经齐）
    python eval_old.py table    # → results/old.md
"""
from __future__ import annotations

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

RUNS = HERE / "runs" / "ds1old"
DS = REV / "shared" / "datasets"
SRCS = ("d1old_band", "d1old_boxmask", "d1old_nl_band", "d1old_bias_band", "d1old_bias_boxmask")
ROWS = [("d1old_none", "无 attention（baseline）"), ("d1old_band", "原 band 融合"), ("d1old_boxmask", "原 box-mask 融合"),
        ("d1old_nl_none", "普通 Non-local（不用 band）"), ("d1old_nl_band", "原 band 融合 + 普通 Non-local"),
        ("d1old_bias_boxmask", "box-mask 当注意力权重"), ("d1old_bias_band", "band 当注意力权重"),
        ("d1old_boxmask_bandbox_nms", "原 box-mask 融合 + Voronoi 定框"), ("d1old_boxmask_fitbox", "原 box-mask 融合 + fit"),
        ("d1old_band_bandbox_nms", "原 band 融合 + Voronoi 定框"), ("d1old_band_fitbox", "原 band 融合 + fit（现主方法）"),
        ("d1old_bias_boxmask_bandbox_nms", "box-mask 当注意力权重 + Voronoi 定框"), ("d1old_bias_boxmask_fitbox", "box-mask 当注意力权重 + fit"),
        ("d1old_nl_band_fitbox", "原 band 融合 + 普通 Non-local + fit"),
        ("d1old_bias_band_bandbox_nms", "band 当注意力权重 + Voronoi 定框"), ("d1old_bias_band_fitbox", "band 当注意力权重 + fit")]
NAME = dict(ROWS)
PAIRS = [("d1old_none", "d1old_band"), ("d1old_none", "d1old_nl_none"), ("d1old_none", "d1old_bias_band"), ("d1old_nl_none", "d1old_bias_band"),
         ("d1old_band", "d1old_bias_band"), ("d1old_nl_band", "d1old_bias_band"), ("d1old_bias_boxmask", "d1old_bias_band"),
         ("d1old_none", "d1old_band_fitbox"), ("d1old_boxmask_fitbox", "d1old_band_fitbox"), ("d1old_boxmask_bandbox_nms", "d1old_band_fitbox"),
         ("d1old_none", "d1old_bias_band_fitbox"), ("d1old_band_fitbox", "d1old_bias_band_fitbox"), ("d1old_nl_none", "d1old_bias_band_fitbox"),
         ("d1old_nl_band_fitbox", "d1old_bias_band_fitbox"), ("d1old_bias_boxmask_fitbox", "d1old_bias_band_fitbox"),
         ("d1old_bias_boxmask_bandbox_nms", "d1old_bias_band_fitbox")]
_GT = {}


def gt(fold):
    if fold not in _GT:
        _GT[fold] = json.load(open(DS / f"ds1old_f{fold}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))
    return _GT[fold]


def seed_metrics(exp, seed):
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        rd = RUNS / exp / f"f{f}_seed{seed}"
        a, b, n = ev.collect(json.load(open(rd / "preds_val.json")), gt(f)["val"]); sv.append(a); tv.append(b); nv += n
        a, b, n = ev.collect(json.load(open(rd / "preds_test.json")), gt(f)["test"]); st.append(a); tt.append(b); nt += n
    conf, f1v = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    m = ev.prf_at(st, tt, nt, conf)
    return {"F1": m["F1"], "precision": m["P"], "recall": m["R"], "AP50": float(ev.ap50(st, tt, nt)), "val_F1": float(f1v)}


def patch():
    ib.set_dataset("ds1")              # 数据集 1 的 slope 网格
    ib.DS = "ds1old"
    ib.HERE = REV
    ib.OUT = HERE / "runs" / "bandbox"
    ib.FIT_CACHE = HERE / "runs" / "cache" / "fit"
    ib.run_dir = lambda exp, f, s: RUNS / exp / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: HERE / "runs" / "cache" / exp / f"f{f}_seed{s}"
    variants = []
    for src in SRCS:
        for kind in ("fitbox", "bandbox_nms"):
            ib.VARIANTS[f"{src}_{kind}"] = (src, ib.VARIANTS[f"d1_s224_abs_{kind}"][1])
            variants.append(f"{src}_{kind}")
    return variants


def prefit(srcs=SRCS, reverse=False, jobs=30):
    from multiprocessing import Pool
    patch()
    todo = [(src, f, s, ph, t) for src in srcs for t in ib.T_GRID for f in ib.FOLDS for s in ib.SEEDS for ph in ("val", "test")
            if not (ib.FIT_CACHE / src / str(t) / f"f{f}_seed{s}_{ph}.json").exists()]
    todo.sort(key=str, reverse=reverse)
    print(f"prefit: {len(todo)} 组，{jobs} 个进程，reverse={reverse}", flush=True)
    with Pool(jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(ib._prefit_one, todo), 1):
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print("prefit done", flush=True)


def build():
    variants = patch()
    ps = [Process(target=ib.build, args=([v],)) for v in variants]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    print("build done", flush=True)


def post():
    ib.prefit(patch(), jobs=28)
    build()


def table():
    R = {}
    for exp, _ in ROWS:
        seeds = [s for s in range(10) if all((RUNS / exp / f"f{f}_seed{s}" / "preds_test.json").exists() for f in range(5))]
        if seeds:
            R[exp] = {s: seed_metrics(exp, s) for s in seeds}
    n_gt = sum(len(r["boxes"]) for f in range(5) for r in gt(f)["test"].values())
    L = [f"# 实验 11：数据集 1 用旧标注（5 折合并 {sum(len(gt(f)['test']) for f in range(5))} 张测试图、{n_gt} 个目标，全部是 pipe）", "",
         "F1 / precision / recall 用合并验证集选的阈值、IoU 0.5。", "",
         "| 方法 | seeds | F1 | precision | recall | AP50 | 合并验证 F1 |", "|---|---|---|---|---|---|---|"]
    for exp, label in ROWS:
        if exp in R:
            g = lambda k: np.mean([x[k] for x in R[exp].values()])   # noqa: E731
            L.append(f"| {label} | {len(R[exp])} | {g('F1'):.3f} | {g('precision'):.3f} | {g('recall'):.3f} | {g('AP50'):.3f} | {g('val_F1'):.3f} |")
    L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
    for a, b in PAIRS:
        if a in R and b in R:
            seeds = sorted(set(R[a]) & set(R[b]))
            cells = []
            for m in ("F1", "AP50"):
                p = paired([R[a][s][m] for s in seeds], [R[b][s][m] for s in seeds])
                cells.append(f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}")
            L.append(f"| {NAME[a]} → {NAME[b]} | " + " | ".join(cells) + " |")
    p = HERE / "runs" / "bandbox" / "chosen.json"
    if p.exists():
        L += ["", "| 变体 | 选中的参数 | 验证 F1 |", "|---|---|---|"]
        L += [f"| {n} | {c['config']} | {c['val_F1_mean']:.3f} |" for n, c in sorted(json.load(open(p, encoding="utf-8")).items())]
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "old.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["post", "prefit", "build", "table"])
    ap.add_argument("--srcs", nargs="+", default=list(SRCS))
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    {"post": post, "table": table, "build": build, "prefit": lambda: prefit(a.srcs, a.reverse)}[a.stage]()
