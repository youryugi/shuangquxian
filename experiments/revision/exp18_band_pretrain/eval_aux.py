"""实验 18 第 2–4 轮汇总（在工作副本 ~/split_v2_mirror 里运行；5 折合并，按 seed 配对；做法同 exp12_split_v2/eval_v2.py）。

    python eval_aux.py prefit --sources <exp...> --seeds 0 1 2 3 4     # 拟合缓存（CPU），每台机器算自己训练的 seed
    python eval_aux.py build  --sources <exp...>                        # 每个变体各自在合并验证集（seed 0–9）上选定框参数
    python eval_aux.py build  --sources <exp...> --seeds 20 ... 29 --fixed   # 新 seed：定框参数固定用 seed 0–9 选出的那组
    python eval_aux.py table  [--seeds ...] [--out aux.md]              # → results/<out>

seed 0–9 的参照臂（c_off_none / c_off_band / c_off_boxmask 及其定框结果）直接读实验 12 的 run；
其他 seed 的参照臂由 train_aux.py --aux none 在本目录下重跑（逐位等同于实验 12 的训练脚本）。
"""
from __future__ import annotations

import argparse
import json
import re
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

RUNS, DATA = HERE / "runs_aux", REV / "shared" / "datasets"
CACHE = RUNS / "cache"
REF = REV / "exp12_split_v2" / "runs"
R2 = ("c_aux_ds1_band", "c_aux_aug_band", "c_aux_both_band", "c_aux_both0_band", "c_aux_both_boxmask")
R3 = ("c_auxf_ds1_band", "c_auxf_aug_band", "c_auxf_both_band", "c_auxj_ds1_band", "c_auxj_both_band", "c_auxj_both0_band")
EXTRA = ("c_auxf_both_boxmask", "c_auxj_both_boxmask")
OFF = ("c_off_none", "c_off_band", "c_off_boxmask")
BASES = [*OFF, *R2, *R3, *EXTRA]
SRC_NAME = {"ds1": "ds1 pipe", "aug": "ds2 增强", "both": "两者"}
BN_NAME = {"": "", "f": "，冻结 BN 统计量", "j": "，同一次前向"}


def name(exp):
    for suf, txt in (("_fitbox", " + fit"), ("_bandbox_nms", " + Voronoi")):
        if exp.endswith(suf):
            return name(exp[:-len(suf)]) + txt
    if exp in OFF:
        return {"c_off_none": "无 attention", "c_off_band": "原 band 融合", "c_off_boxmask": "原 box-mask 融合"}[exp]
    bn, src, zero, arm = re.fullmatch(r"c_aux([fj]?)_(ds1|aug|both)(0?)_(band|boxmask)", exp).groups()
    return (f"{'band' if arm == 'band' else 'box-mask'} + 辅助 batch（{SRC_NAME[src]}{BN_NAME[bn]}"
            f"{'，只前向' if zero else ''}）")


def pairs_for(bases):
    """(A, B)：报 B − A。每个 band 的辅助 batch 臂：+ fit 对主方法、对自己的只前向对照、对同设置的 box-mask 臂、对无 attention；
    再报网络直接输出对原 band 融合。"""
    out = []
    for b in bases:
        m = re.fullmatch(r"c_aux([fj]?)_(ds1|aug|both)_band", b)
        if not m:
            continue
        bn, src = m.groups()
        ctrl = "c_off_band" if bn == "f" else f"c_aux{bn}_{src}0_band"     # 冻结 BN 时只前向 = 原 band 融合（逐位相同）
        out += [("c_off_band_fitbox", f"{b}_fitbox"), (f"{ctrl}_fitbox", f"{b}_fitbox"),
                (f"c_aux{bn}_{src}_boxmask_fitbox", f"{b}_fitbox"), ("c_off_none", f"{b}_fitbox"), ("c_off_band", b)]
    for b in bases:
        if re.fullmatch(r"c_aux[fj]?_both_boxmask", b):
            out.append(("c_off_boxmask_fitbox", f"{b}_fitbox"))
    seen, uniq = set(), []
    for p in out:
        if p not in seen and p[0] != p[1]:
            seen.add(p); uniq.append(p)
    return uniq


def rdir(exp, f, s):
    own = RUNS / "ds2" / exp / f"f{f}_seed{s}"
    return own if own.exists() else REF / "ds2" / exp / f"f{f}_seed{s}"


def chosen_all():
    c = {}
    for p in (REF / "bandbox_ds2" / "chosen.json", RUNS / "bandbox_ds2" / "chosen.json"):
        if p.exists():
            c.update(json.load(open(p, encoding="utf-8")))
    return c


def patch(sources, fixed=False):
    ib.set_dataset("ds2")
    ib.DS = "ds2"
    ib.HERE = REV
    ib.OUT = RUNS / ("bandbox_ds2_fixed" if fixed else "bandbox_ds2")
    ib.FIT_CACHE = CACHE / "fit"
    ib.run_dir = lambda exp, f, s: RUNS / "ds2" / exp / f"f{f}_seed{s}"
    ib.cache_dir = lambda exp, f, s: CACHE / exp / f"f{f}_seed{s}"
    grid = ib.VARIANTS["hbatbox_flipfix_abs_fitbox"][1], ib.VARIANTS["hbatbox_flipfix_abs_bandbox_nms"][1]
    prev = chosen_all()
    variants = []
    for src in sources:
        for kind, g in zip(("fitbox", "bandbox_nms"), grid):
            v = f"{src}_{kind}"
            if fixed:      # 只用 seed 0–9 上选中的那一组参数（必须是网格里的原对象，类型一致）
                cfg = [c for c in g if list(c) == prev[v]["config"]]
                assert len(cfg) == 1, (v, prev[v]["config"])
                g = cfg
            ib.VARIANTS[v] = (src, g)
            variants.append(v)
    return variants


def prefit(sources, seeds):
    variants = patch(sources)
    ib.SEEDS = list(seeds)
    ib.prefit(variants, jobs=30)


def build(sources, seeds, fixed):
    variants = patch(sources, fixed)
    ib.SEEDS = list(seeds)
    ps = [Process(target=ib.build, args=([v],)) for v in variants]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    print("build done", flush=True)


_GT = {}


def gt(f):
    if f not in _GT:
        _GT[f] = json.load(open(DATA / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))
    return _GT[f]


def seed_metrics(exp, seed):
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        rd = rdir(exp, f, seed)
        a, b, n = ev.collect(json.load(open(rd / "preds_val.json")), gt(f)["val"]); sv.append(a); tv.append(b); nv += n
        a, b, n = ev.collect(json.load(open(rd / "preds_test.json")), gt(f)["test"]); st.append(a); tt.append(b); nt += n
    conf, f1v = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    m = ev.prf_at(st, tt, nt, conf)
    return {"F1": m["F1"], "P": m["P"], "R": m["R"], "AP50": float(ev.ap50(st, tt, nt)), "valF1": float(f1v), "n": nt}


def band_iou(exp, seed):
    """该 seed 5 折的 band IoU 平均（训练脚本记在 run_info 里：56×56、阈值 0.5、全集合并）。"""
    out = {}
    for ph in ("val", "test"):
        v = [json.load(open(rdir(exp, f, seed) / "run_info.json", encoding="utf-8"))["attn_band_iou"][ph] for f in range(5)]
        out[ph] = float(np.mean(v))
    return out


def cell(p):
    return f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}"


def table(seeds, out):
    def complete(exp):
        return all((rdir(exp, f, s) / "preds_test.json").exists() for f in range(5) for s in seeds)

    rows = BASES + [f"{b}_{k}" for k in ("fitbox", "bandbox_nms") for b in BASES if b != "c_off_none"]
    R = {k: [seed_metrics(k, s) for s in seeds] for k in rows if complete(k)}
    n = next(iter(R.values()))[0]["n"]
    L = [f"# 实验 18：注意力监督专用的辅助 batch（数据集 2，v2 划分，5 折合并，seed {seeds[0]}–{seeds[-1]}）", "",
         f"F1 用合并验证集选的阈值、IoU 0.5；测试目标 {n} 个。验证 F1 = 同一阈值在合并验证集上的 F1（选方案只看这一列）。", "",
         "| 方法 | F1 | P | R | AP50 | 验证 F1 |", "|---|---|---|---|---|---|"]
    for k in rows:
        if k in R:
            L.append(f"| {name(k)} | " + " | ".join(f"{np.mean([x[m] for x in R[k]]):.3f}" for m in ("F1", "P", "R", "AP50", "valF1")) + " |")
    L += ["", "| 配对（B − A） | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|"]
    for a, b in pairs_for([k for k in BASES if k in R]):
        if a in R and b in R:
            L.append(f"| {name(a)} → {name(b)} | " + " | ".join(
                cell(paired([x[m] for x in R[a]], [x[m] for x in R[b]])) for m in ("F1", "AP50")) + " |")
    att = [b for b in BASES if b != "c_off_none" and b in R]
    I = {b: [band_iou(b, s) for s in seeds] for b in att}
    L += ["", "## 预测的注意力图与监督掩码的 IoU（每个 seed 先对 5 折平均）", "",
          "band 臂对 band 掩码、box-mask 臂对框掩码，两类之间不能直接比。", "",
          "| 臂 | 验证 IoU | 测试 IoU | 对同掩码的原融合臂：测试 IoU 差 [95% CI]，胜/负 |", "|---|---|---|---|"]
    for b in att:
        ref = "c_off_boxmask" if b.endswith("boxmask") else "c_off_band"
        d = "—" if b == ref or ref not in I else cell(paired([x["test"] for x in I[ref]], [x["test"] for x in I[b]]))
        L.append(f"| {name(b)} | {np.mean([x['val'] for x in I[b]]):.3f} | {np.mean([x['test'] for x in I[b]]):.3f} | {d} |")
    chosen = chosen_all()
    L += ["", "## 定框参数（各变体各自在 seed 0–9 的合并验证集上选；其他 seed 沿用）", "",
          "| 变体 | (t, s_seed, mode, NMS) | seed 0–9 验证 F1 |", "|---|---|---|"]
    L += [f"| {name(k)} | {chosen[k]['config']} | {chosen[k]['val_F1_mean']:.3f} |" for k in rows if k in chosen and k in R]
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / out).write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prefit", "build", "table"])
    ap.add_argument("--sources", nargs="+", default=list(R2))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--fixed", action="store_true")
    ap.add_argument("--out", default="aux.md")
    a = ap.parse_args()
    {"prefit": lambda: prefit(a.sources, a.seeds), "build": lambda: build(a.sources, a.seeds, a.fixed),
     "table": lambda: table(a.seeds, a.out)}[a.stage]()
