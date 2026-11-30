"""实验 8 汇总（5 折合并，按 seed 配对）。原结构的行直接用实验 1 / 实验 7 的同 seed run（复现检查逐位相同）。

    python eval_path.py table --seeds 0 1 2              # 网络直接输出 → results/summary.md
    python eval_path.py post  --seeds 0 1 2              # 拟合定框（与实验 1 同一网格、同一选参口径；按所给 seed 的验证集选参）
    python eval_path.py fit   --seeds 0 1 2              # → results/fit.md
    过线的结构补到 10 seeds：--seeds 0..9 --pos c --variants orig early nlattn --out summary10 / fit10。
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
import train_basic as tb  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from eval_pos import seed_metrics  # noqa: E402

NEW, NEWCACHE = HERE / "runs" / "ds2", HERE / "runs" / "cache"
E1, E7 = REV / "exp1_basic" / "runs_cv", REV / "exp7_band_positive" / "runs"
# 原结构的 arm 放在哪：(run 根目录, 缓存根目录)
ORIG = {
    "c_orig_none": (E1 / "ds2" / "hbatbox_flipfix_none", None),
    "c_orig_band": (E1 / "ds2" / "hbatbox_flipfix_abs", E1 / "bandbox_cache" / "hbatbox_flipfix_abs"),
    "c_orig_boxmask": (E1 / "ds2" / "hbatbox_flipfix_boxmask", E1 / "bandbox_cache" / "hbatbox_flipfix_boxmask"),
    "c_orig_oracle": (E1 / "ds2" / "hbatbox_flipfix_oracle", None),
    "c_orig_unsup": (E1 / "ds2" / "hbatbox_flipfix_unsup", None),
    "t_orig_none": (E7 / "ds2" / "pos_boxtop", None),
    "t_orig_band": (E7 / "ds2" / "pos_boxtop_abs", E7 / "cache" / "pos_boxtop_abs"),
    "t_orig_boxmask": (E7 / "ds2" / "pos_boxtop_boxmask", E7 / "cache" / "pos_boxtop_boxmask"),
}
ARMS = [("orig", a) for a in ("none", "band", "boxmask", "unsup", "oracle")] + [("early", a) for a in ("band", "boxmask", "unsup", "oracle")] \
    + [("strip", a) for a in ("none", "band", "boxmask", "oracle")] + [("nlattn", a) for a in ("band", "boxmask", "unsup")]
VNAME = {"orig": "原结构", "early": "① 融合挪到 bottleneck 前", "strip": "② 融合后长条卷积", "nlattn": "③ attention 头加 Non-local"}
ANAME = {"none": "无 attention", "band": "band", "boxmask": "box-mask", "unsup": "不监督", "oracle": "真实 band"}
POS = {"c": "框中心做正样本（实验 1 原 baseline）", "t": "框反推顶点做正样本（实验 7 新 baseline）"}
METRICS = ("F1", "precision", "recall", "AP50", "R@2 IoU0.3")


def run_root(name):
    return ORIG[name][0] if name in ORIG else NEW / name


def cache_root(name):
    return ORIG[name][1] if name in ORIG else NEWCACHE / name


def complete(name, seed):
    return all((run_root(name) / f"f{f}_seed{seed}" / "preds_test.json").exists() for f in range(5))


_GT_BAND = {}


def band_iou(name, seed):
    """测试集 band IoU（attention > 0.5 对 56×56 监督目标），5 折合并。"""
    inter = union = 0.0
    for f in range(5):
        if f not in _GT_BAND:
            ds = tb.PreparedDataset(ib.data_dir(f), "test")
            _GT_BAND[f] = {ds[i][-1]["stem"]: ds[i][5][0].numpy() > 0.5 for i in range(len(ds))}
        z = np.load(cache_root(name) / f"f{f}_seed{seed}" / "attn_test.npz")
        for stem, gt in _GT_BAND[f].items():
            a = z[stem].astype(np.float32) > 0.5
            inter += float((a & gt).sum()); union += float((a | gt).sum())
    return inter / union


def fmt(p):
    return f"{p['delta_mean']:+.3f} ({p['wins']}/{p['ties']}/{p['losses']})"


def pair_list(p, variants):
    """(说明, A, B)：差 = B − A。"""
    out = []
    for v in variants:
        base = f"{p}_strip_none" if v == "strip" else f"{p}_orig_none"
        out.append((f"{VNAME[v]}：同结构无 attention → band", base, f"{p}_{v}_band"))
        if v != "orig":
            out.append((f"{VNAME[v]}：原结构 band → 新结构 band", f"{p}_orig_band", f"{p}_{v}_band"))
        out.append((f"{VNAME[v]}：box-mask → band", f"{p}_{v}_boxmask", f"{p}_{v}_band"))
        if v != "strip":
            out.append((f"{VNAME[v]}：不监督 → band", f"{p}_{v}_unsup", f"{p}_{v}_band"))
    for v in [x for x in ("early", "strip") if x in variants]:
        out.append((f"{VNAME[v]}：原结构真实 band → 新结构真实 band", f"{p}_orig_oracle", f"{p}_{v}_oracle"))
    if "strip" in variants:
        out.append(("② 不加 attention 只加长条卷积：原 baseline → baseline + 长条卷积", f"{p}_orig_none", f"{p}_strip_none"))
    return out


def table(seeds, out, positions, variants):
    L = [f"# 实验 8：band 进入检测器的结构（5 折合并，seed {seeds}，网络直接输出，不做拟合定框）", "",
         "F1 / precision / recall 用验证集选的阈值、IoU 0.5；R@2 = 每图分数最高的 2 个框；band IoU 只对 band 监督的组有意义。", ""]
    for p, title in [(p, POS[p]) for p in positions]:
        R = {f"{p}_{v}_{a}": {s: seed_metrics(run_root(f"{p}_{v}_{a}"), s, False) for s in seeds if v in variants and complete(f"{p}_{v}_{a}", s)}
             for v, a in ARMS}
        L += [f"## {title}", "", "| 结构 | arm | " + " | ".join(METRICS) + " | band IoU | seeds |", "|---|---|" + "---|" * (len(METRICS) + 2)]
        for v, a in ARMS:
            name = f"{p}_{v}_{a}"
            r = R[name]
            if not r:
                continue
            iou = f"{np.mean([band_iou(name, s) for s in r]):.3f}" if a == "band" else "—"
            L.append(f"| {VNAME[v]} | {ANAME[a]} | " + " | ".join(f"{np.mean([x[m] for x in r.values()]):.3f}" for m in METRICS)
                     + f" | {iou} | {len(r)} |")
        L += ["", "| 配对（B − A，胜/平/负） | ΔF1 | ΔAP50 |", "|---|---|---|"]
        for label, a, b in pair_list(p, variants):
            common = sorted(set(R.get(a, {})) & set(R.get(b, {})))
            if common:
                L.append(f"| {label} | " + " | ".join(fmt(paired([R[a][s][m] for s in common], [R[b][s][m] for s in common]))
                                                     for m in ("F1", "AP50")) + " |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / f"{out}.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


# ───────────────────────── 拟合定框 ─────────────────────────
SRCS = [f"{p}_{v}_{a}" for p in ("c", "t") for v in ("orig", "early", "strip", "nlattn") for a in ("band", "boxmask")]


def patch(seeds, positions, variants):
    ib.set_dataset("ds2")
    ib.HERE = REV
    ib.SEEDS = list(seeds)
    ib.OUT = HERE / "runs" / f"bandbox_s{len(seeds)}"
    ib.FIT_CACHE = NEWCACHE / "fit"
    ib.run_dir = lambda exp, f, s: (run_root(exp) if exp in SRCS else NEW / f"{exp}_s{len(seeds)}") / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: cache_root(exp) / f"f{f}_seed{s}"
    srcs = [s for s in SRCS if s[0] in positions and s.split("_")[1] in variants and all(complete(s, k) for k in seeds)]
    for s in srcs:
        ib.VARIANTS[f"{s}_fitbox"] = (s, ib.VARIANTS["hbatbox_flipfix_abs_fitbox"][1])
    return [f"{s}_fitbox" for s in srcs]


def post(seeds, positions, variant_names):
    variants = patch(seeds, positions, variant_names)
    ib.prefit(variants, jobs=28)
    for i in range(0, len(variants), 8):
        ps = [Process(target=ib.build, args=([v],)) for v in variants[i:i + 8]]
        for p in ps:
            p.start()
        for p in ps:
            p.join()
        assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]


def fit(seeds, out, positions, variant_names):
    k = len(seeds)
    L = [f"# 实验 8：加拟合定框之后（5 折合并，seed {seeds}；定框参数按这些 seed 的合并验证集选）", ""]
    for p, title in [(p, POS[p]) for p in positions]:
        L += [f"## {title}", "", "| 结构 | band + fit F1 | band + fit AP50 | box-mask + fit F1 | 对同结构无 attention（ΔF1） | 对原结构 band + fit（ΔF1） |",
              "|---|---|---|---|---|---|"]
        R = {}
        for v in variant_names:
            for a in ("band", "boxmask"):
                d = NEW / f"{p}_{v}_{a}_fitbox_s{k}"
                if d.exists():
                    R[(v, a)] = [seed_metrics(d, s, False) for s in seeds]
        for v in variant_names:
            if (v, "band") not in R:
                continue
            base = [seed_metrics(run_root(f"{p}_strip_none" if v == "strip" else f"{p}_orig_none"), s, False) for s in seeds]
            f1 = lambda r: [x["F1"] for x in r]  # noqa: E731
            L.append(f"| {VNAME[v]} | {np.mean(f1(R[(v, 'band')])):.3f} | {np.mean([x['AP50'] for x in R[(v, 'band')]]):.3f} | "
                     f"{np.mean(f1(R[(v, 'boxmask')])):.3f} | {fmt(paired(f1(base), f1(R[(v, 'band')])))} | "
                     + ("—" if v == "orig" else fmt(paired(f1(R[("orig", "band")]), f1(R[(v, "band")])))) + " |")
        L.append("")
    chosen = json.load(open(HERE / "runs" / f"bandbox_s{k}" / "chosen.json", encoding="utf-8"))
    L += ["## 验证集选中的定框参数", "", "| 变体 | (t, s_seed, mode, NMS) | 验证 F1 |", "|---|---|---|"]
    L += [f"| {n} | {c['config']} | {c['val_F1_mean']:.3f} |" for n, c in sorted(chosen.items())]
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / f"{out}.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["table", "post", "fit"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default=None)
    ap.add_argument("--pos", nargs="+", default=["c", "t"], choices=["c", "t"])
    ap.add_argument("--variants", nargs="+", default=["orig", "early", "strip", "nlattn"], choices=["orig", "early", "strip", "nlattn"])
    a = ap.parse_args()
    if a.stage == "table":
        table(a.seeds, a.out or "summary", a.pos, a.variants)
    elif a.stage == "post":
        post(a.seeds, a.pos, a.variants)
    else:
        fit(a.seeds, a.out or "fit", a.pos, a.variants)
