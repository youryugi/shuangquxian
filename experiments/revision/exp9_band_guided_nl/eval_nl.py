"""实验 9 汇总（5 折合并，按 seed 配对）。参照行直接用实验 1 / 4 / 7 的同 seed run。

    python eval_nl.py table [--seeds 0 1 2 --out summary3]   # 网络直接输出 → results/summary.md
    python eval_nl.py post                                    # bias 的 band / box-mask 走实验 1 同一套拟合定框（同网格、合并验证集选参）
    python eval_nl.py fit                                     # → results/fit.md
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
for p in ("exp1_basic", "shared", "exp7_band_positive"):
    sys.path.insert(0, str(REV / p))
import infer_bandbox as ib  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from eval_pos import seed_metrics  # noqa: E402

NEW, NEWCACHE = HERE / "runs" / "ds2", HERE / "runs" / "cache"
E1, E7 = REV / "exp1_basic" / "runs_cv" / "ds2", REV / "exp7_band_positive" / "runs" / "ds2"
REF = {
    "c_ref_none": E1 / "hbatbox_flipfix_none", "c_ref_band": E1 / "hbatbox_flipfix_abs", "c_ref_boxmask": E1 / "hbatbox_flipfix_boxmask",
    "c_ref_nonlocal": E1 / "hbatbox_flipfix_nonlocal", "c_ref_bandfit": E1 / "hbatbox_flipfix_abs_fitbox",
    "t_ref_none": E7 / "pos_boxtop", "t_ref_band": E7 / "pos_boxtop_abs", "t_ref_boxmask": E7 / "pos_boxtop_boxmask",
    "t_ref_bandfit": E7 / "pos_boxtop_abs_fitbox",
}
ROWS = [("ref_none", "无 attention（baseline）"), ("ref_band", "原 band 融合"), ("ref_boxmask", "原 box-mask 融合"),
        ("ref_nonlocal", "参照：实验 4 的 Non-local（子采样 2）"),
        ("nl_none", "普通 Non-local"), ("nl_band", "原 band 融合 + 普通 Non-local"),
        ("bias_band", "band 当注意力权重"), ("bias_boxmask", "box-mask 当注意力权重"), ("bias_unsup", "不监督的图当注意力权重"),
        ("aff_band", "注意力监督到自己的 band"), ("aff_boxmask", "注意力监督到自己的框"),
        ("strict_band", "band 当注意力权重（严格）"), ("strict_boxmask", "box-mask 当注意力权重（严格）"), ("strict_unsup", "不监督的图当注意力权重（严格）")]
NAME = dict(ROWS)
PAIRS = [("ref_none", "nl_none"), ("ref_none", "bias_band"), ("ref_none", "aff_band"),
         ("nl_none", "bias_band"), ("nl_none", "aff_band"), ("ref_band", "bias_band"), ("ref_band", "aff_band"),
         ("nl_band", "bias_band"), ("bias_unsup", "bias_band"), ("bias_boxmask", "bias_band"), ("aff_boxmask", "aff_band"),
         ("ref_none", "strict_band"), ("nl_none", "strict_band"), ("bias_band", "strict_band"), ("strict_boxmask", "strict_band"),
         ("strict_unsup", "strict_band")]
POS = {"c": "框中心做正样本（论文原 baseline）", "t": "框反推顶点做正样本（实验 7 新 baseline）"}
METRICS = ("F1", "precision", "recall", "AP50", "R@2 IoU0.3")


def root(name):
    return REF[name] if name in REF else NEW / name


def complete(name, seed):
    return all((root(name) / f"f{f}_seed{seed}" / "preds_test.json").exists() for f in range(5))


def on_band(name, seeds):
    v = [json.load(open(root(name) / f"f{f}_seed{s}" / "run_info.json", encoding="utf-8")).get("attention_on_own_band_test")
         for s in seeds for f in range(5)]
    v = [x for x in v if x is not None]
    return f"{np.mean(v):.2f}" if v else "—"


def cell(p):
    return f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}"


def table(seeds, out):
    L = [f"# 实验 9：band 引导的 Non-local 融合（5 折合并，seed {seeds}，网络直接输出，不做拟合定框）", "",
         "F1 / precision / recall 用验证集选的阈值、IoU 0.5；R@2 = 每图分数最高的 2 个框。"
         "注意力命中率 = 测试图上，框内或 band 上的格有多少注意力落在它自己那条 band 上。", ""]
    for p, title in POS.items():
        R = {k: {s: seed_metrics(root(f"{p}_{k}"), s, False) for s in seeds if f"{p}_{k}" in REF or (NEW / f"{p}_{k}").exists()
                 if complete(f"{p}_{k}", s)} for k, _ in ROWS if f"{p}_{k}" in REF or not k.startswith("ref_")}
        L += [f"## {title}", "", "| 方法 | " + " | ".join(METRICS) + " | 注意力命中率 | seeds |", "|---|" + "---|" * (len(METRICS) + 2)]
        for k, label in ROWS:
            r = R.get(k)
            if r:
                hit = "—" if k.startswith("ref_") else on_band(f"{p}_{k}", list(r))
                L.append(f"| {label} | " + " | ".join(f"{np.mean([x[m] for x in r.values()]):.3f}" for m in METRICS) + f" | {hit} | {len(r)} |")
        L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
        for a, b in PAIRS:
            common = sorted(set(R.get(a, {})) & set(R.get(b, {})))
            if common:
                L.append(f"| {NAME[a]} → {NAME[b]} | " + " | ".join(
                    cell(paired([R[a][s][m] for s in common], [R[b][s][m] for s in common])) for m in ("F1", "AP50")) + " |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / f"{out}.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


# ───────────────────────── 拟合定框（10 seeds） ─────────────────────────
SRCS = [f"{p}_bias_{a}" for p in ("c", "t") for a in ("band", "boxmask")]


def patch():
    ib.set_dataset("ds2")
    ib.HERE = REV
    ib.OUT = HERE / "runs" / "bandbox"
    ib.FIT_CACHE = NEWCACHE / "fit"
    ib.run_dir = lambda exp, f, s: NEW / exp / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: NEWCACHE / exp / f"f{f}_seed{s}"
    for s in SRCS:
        ib.VARIANTS[f"{s}_fitbox"] = (s, ib.VARIANTS["hbatbox_flipfix_abs_fitbox"][1])
    return [f"{s}_fitbox" for s in SRCS]


def post():
    variants = patch()
    ib.prefit(variants, jobs=28)
    ps = [Process(target=ib.build, args=([v],)) for v in variants]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]


def fit():
    seeds = list(range(10))
    L = ["# 实验 9：加拟合定框之后（5 折合并，10 seeds；定框参数按合并验证集选，与实验 1 同一网格）", "",
         "| 正样本 | 方法 | F1 | AP50 |", "|---|---|---|---|"]
    R = {}
    for p in POS:
        for k, label in (("ref_none", "无 attention，网络直接输出"), ("ref_bandfit", "原 band 融合 + fit（现主方法）"),
                         ("bias_band", "band 当注意力权重，网络直接输出"), ("bias_band_fitbox", "band 当注意力权重 + fit"),
                         ("bias_boxmask_fitbox", "box-mask 当注意力权重 + fit")):
            R[(p, k)] = [seed_metrics(root(f"{p}_{k}"), s, False) for s in seeds]
            L.append(f"| {'框中心' if p == 'c' else '框反推顶点'} | {label} | {np.mean([x['F1'] for x in R[(p, k)]]):.3f} | "
                     f"{np.mean([x['AP50'] for x in R[(p, k)]]):.3f} |")
    L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
    for p in POS:
        for a, b in (("ref_none", "bias_band_fitbox"), ("ref_bandfit", "bias_band_fitbox"), ("bias_band", "bias_band_fitbox"),
                     ("bias_boxmask_fitbox", "bias_band_fitbox")):
            L.append(f"| {'框中心' if p == 'c' else '框反推顶点'}：{a} → {b} | " + " | ".join(
                cell(paired([x[m] for x in R[(p, a)]], [x[m] for x in R[(p, b)]])) for m in ("F1", "AP50")) + " |")
    chosen = json.load(open(HERE / "runs" / "bandbox" / "chosen.json", encoding="utf-8"))
    L += ["", "| 变体 | 选中的 (t, s_seed, mode, NMS) | 验证 F1 |", "|---|---|---|"]
    L += [f"| {n} | {c['config']} | {c['val_F1_mean']:.3f} |" for n, c in sorted(chosen.items())]
    txt = "\n".join(L)
    (HERE / "results" / "fit.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


# ───────────────────────── 补充对照（10 seeds）：拟合定框的提升到底来自哪里 ─────────────────────────
EXTRA = [(f"{p}_{s}", k) for p in ("c", "t") for s, k in (("nl_band", "fitbox"), ("bias_unsup", "fitbox"), ("bias_band", "bandbox_nms"),
                                                           ("bias_boxmask", "bandbox_nms"), ("nl_band", "bandbox_nms"))]


def post2():
    patch()
    variants = []
    for src, kind in EXTRA:
        ib.VARIANTS[f"{src}_{kind}"] = (src, ib.VARIANTS[f"hbatbox_flipfix_abs_{kind}"][1])
        variants.append(f"{src}_{kind}")
    ib.prefit(variants, jobs=28)
    for i in range(0, len(variants), 5):
        ps = [Process(target=ib.build, args=([v],)) for v in variants[i:i + 5]]
        for p in ps:
            p.start()
        for p in ps:
            p.join()
        assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]


def fit2():
    seeds = list(range(10))
    rows = [("ref_none", "无 attention"), ("nl_none", "普通 Non-local（不用 band）"), ("bias_boxmask", "box-mask 当注意力权重"),
            ("bias_boxmask_bandbox_nms", "box-mask 当注意力权重 + Voronoi 定框"), ("bias_boxmask_fitbox", "box-mask 当注意力权重 + fit"),
            ("bias_unsup_fitbox", "不监督的图当注意力权重 + fit"), ("ref_bandfit", "原 band 融合 + fit（现主方法）"),
            ("nl_band_fitbox", "原 band 融合 + 普通 Non-local + fit"), ("nl_band_bandbox_nms", "原 band 融合 + 普通 Non-local + Voronoi 定框"),
            ("bias_band", "band 当注意力权重"), ("bias_band_bandbox_nms", "band 当注意力权重 + Voronoi 定框"),
            ("bias_band_fitbox", "band 当注意力权重 + fit")]
    L = ["# 实验 9：band 当注意力权重 + fit 对各个对照（5 折合并，10 seeds；每个变体的定框参数各自按合并验证集选）", ""]
    for p, title in POS.items():
        R = {k: [seed_metrics(root(f"{p}_{k}"), s, False) for s in seeds] for k, _ in rows}
        L += [f"## {title}", "", "| 方法 | F1 | AP50 | band 当注意力权重 + fit 比它高（ΔF1 [95% CI]，胜/负） |", "|---|---|---|---|"]
        for k, label in rows:
            d = "—" if k == "bias_band_fitbox" else cell(paired([x["F1"] for x in R[k]], [x["F1"] for x in R["bias_band_fitbox"]]))
            L.append(f"| {label} | {np.mean([x['F1'] for x in R[k]]):.3f} | {np.mean([x['AP50'] for x in R[k]]):.3f} | {d} |")
        L.append("")
    chosen = json.load(open(HERE / "runs" / "bandbox" / "chosen.json", encoding="utf-8"))
    L += ["| 变体 | 选中的参数 | 验证 F1 |", "|---|---|---|"]
    L += [f"| {n} | {c['config']} | {c['val_F1_mean']:.3f} |" for n, c in sorted(chosen.items())]
    txt = "\n".join(L)
    (HERE / "results" / "fit_controls.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["table", "post", "fit", "post2", "fit2"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--out", default="summary")
    a = ap.parse_args()
    {"table": lambda: table(a.seeds, a.out), "post": post, "fit": fit, "post2": post2, "fit2": fit2}[a.stage]()
