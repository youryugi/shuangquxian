"""实验 19 第 3 轮：用实例图定框（instfit）+ 汇总。在 v2 工作副本的 exp19_fpn_geometry/ 下运行（runs_r2）。

    python inst19.py export [--jobs 4]   # 每个 fpi224 run：val / test 每个分数 ≥ 0.1 的检测，用它中心格的实例分支算 M̂_k、D̂_k，存候选框
    python inst19.py decode [--jobs 16]  # 参数网格，seed 10–12 的合并验证集选参 → runs_r2/instfit_ds2.json
    python inst19.py report              # → results/r3.md

instfit：检测 → 它中心所在格的动态参数 → 这个实例的 M̂_k（band 区域）和 D̂_k（到它中心线的距离）；
  kind = mask：M̂_k ≥ t（t ∈ {0.3, 0.5, 0.7}）的像素的外接框；kind = dist：D̂_k · 32 ≤ d（d ∈ {4, 8, 12} px）的像素的外接框（少于 10 个像素不动）；
  再与检测框取并 / 替换（mode），s_seed ∈ {0.1, 0.3}，NMS ∈ {None, 0.5, 0.7}：6 × 2 × 2 × 3 = 72 组，验证集选。
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp15_band_attention"))
sys.path.insert(0, str(REV / "shared"))
sys.path.insert(0, str(HERE))
RUNS = HERE / "runs_r2"
DATA = REV / "shared" / "datasets"
DS, PRE, SEEDS = "ds2", "c_", [10, 11, 12]
ARMS = ["fpi224_band", "fpi224_boxmask"]
KEYS = [("mask", 0.3), ("mask", 0.5), ("mask", 0.7), ("dist", 4.0), ("dist", 8.0), ("dist", 12.0)]
GRID = list(itertools.product(range(len(KEYS)), (0.1, 0.3), ("union", "replace"), (None, 0.5, 0.7)))


def tag(f, s):
    return f"f{f}_seed{s}"


def bbox(m):
    ys, xs = np.nonzero(m)
    if len(ys) < 10:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def export_one(job):
    import torch
    import ba_common  # noqa: F401
    import train_basic as tb
    arm, f, s = job
    run, cache = RUNS / DS / f"{PRE}ba_{arm}" / tag(f, s), RUNS / "cache" / f"{PRE}ba_{arm}" / tag(f, s)
    if (cache / "inst_test.json").exists():
        return 0
    M = importlib.import_module("methods.fpi224")
    model = M.build(arm.split("_")[1], s)
    model.load_state_dict(torch.load(run / "final.pth", map_location=tb.device))
    model.eval(); model.attn_override = None; model.aux = {}
    for phase in ("val", "test"):
        dsx = tb.PreparedDataset(DATA / f"{DS}_f{f}_s100_hbatbox", phase, "masks_band")
        dets = json.load(open(cache / f"dets_{phase}.json")); metas = json.load(open(cache / f"meta_{phase}.json"))
        out = {}
        with torch.no_grad():
            for i in range(len(dsx)):
                img, *_, meta = dsx[i]
                stem = meta["stem"]
                sx, sy = metas[stem]["scale"]
                idx = [k for k, d in enumerate(dets[stem]) if d[4] >= 0.1]
                out[stem] = {}
                if not idx:
                    continue
                model(img.unsqueeze(0).to(tb.device))
                d = np.array([dets[stem][k] for k in idx], np.float32)
                cx = torch.tensor((d[:, 0] + d[:, 2]) / 2 * sx, device=tb.device)
                cy = torch.tensor((d[:, 1] + d[:, 3]) / 2 * sy, device=tb.device)
                lg = model.instance_maps(0, cx, cy)
                Mh = torch.sigmoid(lg[:, 0]).cpu().numpy(); Dh = torch.sigmoid(lg[:, 1]).cpu().numpy() * 32.0
                for j, k in enumerate(idx):
                    out[stem][str(k)] = [bbox(Mh[j] >= v) if kind == "mask" else bbox(Dh[j] <= v) for kind, v in KEYS]
        json.dump(out, open(cache / f"inst_{phase}.json", "w"))
    return 1


def cmd_export(a):
    jobs = [(arm, f, s) for arm in ARMS for f in range(5) for s in SEEDS]
    with Pool(a.jobs) as p:
        n = sum(p.map(export_one, jobs))
    print(f"export done: {n} runs", flush=True)


def nms(dets, thr):
    import geo19 as g
    return g.nms(dets, thr)


def decode_one(job):
    import evaluate as ev
    arm, f, s, phase = job
    c = RUNS / "cache" / f"{PRE}ba_{arm}" / tag(f, s)
    dets = json.load(open(c / f"dets_{phase}.json")); metas = json.load(open(c / f"meta_{phase}.json"))
    inst = json.load(open(c / f"inst_{phase}.json"))
    gt = json.load(open(DATA / f"{DS}_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))[phase]
    out = []
    for ki, s_seed, mode, nt in GRID:
        preds = {}
        for stem, dd in dets.items():
            sx, sy = metas[stem]["scale"]
            new = []
            for i, d in enumerate(dd):
                bx = inst.get(stem, {}).get(str(i), [None] * len(KEYS))[ki] if d[4] >= s_seed else None
                if bx is None:
                    new.append(list(d)); continue
                x1, y1, x2, y2 = d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy
                nb = bx if mode == "replace" else (min(x1, bx[0]), min(y1, bx[1]), max(x2, bx[2]), max(y2, bx[3]))
                new.append([nb[0] / sx, nb[1] / sy, nb[2] / sx, nb[3] / sy, float(d[4])])
            preds[stem] = nms(new, nt)
        out.append(ev.collect(preds, gt))
    return job, out


def cmd_decode(a):
    import evaluate as ev
    jobs = [(arm, f, s, ph) for arm in ARMS for f in range(5) for s in SEEDS for ph in ("val", "test")]
    res = {}
    with Pool(a.jobs) as p:
        for job, out in p.imap_unordered(decode_one, jobs):
            res[job] = out
    summary = {}
    for arm in ARMS:
        per = {}
        for ci in range(len(GRID)):
            rows = []
            for s in SEEDS:
                pool = lambda ph: [res[(arm, f, s, ph)][ci] for f in range(5)]  # noqa: E731
                cc = lambda xs: (np.concatenate([x[0] for x in xs]), np.concatenate([x[1] for x in xs]), sum(x[2] for x in xs))  # noqa: E731
                conf, vf = ev.select_conf(*cc(pool("val")))
                ts = cc(pool("test"))
                rows.append((float(vf), float(ev.prf_at(*ts, conf)["F1"]), float(ev.ap50(*ts))))
            per[ci] = rows
        best = max(per, key=lambda ci: np.mean([x[0] for x in per[ci]]))
        ki, s_seed, mode, nt = GRID[best]
        summary[arm] = dict(config=[list(KEYS[ki]), s_seed, mode, nt], val=[x[0] for x in per[best]], test=[x[1] for x in per[best]],
                            ap50=[x[2] for x in per[best]], seeds=SEEDS)
        print(arm, summary[arm]["config"], f"val {np.mean(summary[arm]['val']):.3f} test {np.mean(summary[arm]['test']):.3f}", flush=True)
    json.dump(summary, open(RUNS / "instfit_ds2.json", "w"), indent=1)


def cmd_report(a):
    import report19 as r
    from aggregate_cv import paired
    r.v2.RUNS = RUNS
    inst = json.load(open(RUNS / "instfit_ds2.json"))
    g1 = json.load(open(HERE / "runs" / "geofit_ds2.json"))["ba_fpg_band"]
    vals = {}

    def get(k):
        if k in vals:
            return vals[k]
        arm, kind = k.split(":")
        if kind == "inst":
            vals[k] = (np.array(inst[arm]["test"]), np.array(inst[arm]["ap50"]))
        elif kind == "geo":      # 第 1 轮的投票解码（参数在 seed 10–19 上选），取 seed 10–12
            ix = [g1["seeds"].index(s) for s in SEEDS]
            vals[k] = (np.array(g1["test"])[ix], np.array(g1["ap50"])[ix])
        else:
            vals[k] = r.values(DS, PRE, None, SEEDS, k)
        return vals[k]
    rows = [("无注意力 baseline", "orig_none"), ("论文原方法", "orig_band"), ("FPN 224（fpr224）", "fpr224_band"),
            ("FPN 224 + 合并距离场（fpd224）", "fpd224_band"), ("FPN 224 + 逐实例 Region / 距离场（fpi224）", "fpi224_band"),
            ("fpi224，box-mask", "fpi224_boxmask")]
    L = ["# 实验 19 第 3 轮：逐实例 Region + 距离场（数据集 2，seed 10–12）", "",
         "测试 F1（5 折合并，3 seeds 均值），括号里 AP50。fit / instfit 参数在 seed 10–12 的合并验证集上选。"
         f"instfit 选中：band {inst['fpi224_band']['config']}，box-mask {inst['fpi224_boxmask']['config']}。", "",
         "| 方法 | 测试 band IoU | 网络输出 | 换均匀图 | + fit | + 实例图定框 |", "|---|---|---|---|---|---|"]
    for name, arm in rows:
        net = get(f"{arm}:net")
        row = [name, "", f"{net[0].mean():.3f} ({net[1].mean():.3f})", "", "", ""]
        if arm != "orig_none":
            row[1] = f"{r.band_iou(DS, PRE, arm, SEEDS):.3f}"
            row[3] = f"{get(f'{arm}:uni')[0].mean():.3f}"
            fi = get(f"{arm}:fit"); row[4] = f"{fi[0].mean():.3f} ({fi[1].mean():.3f})"
        if arm in inst:
            x = get(f"{arm}:inst"); row[5] = f"{x[0].mean():.3f} ({x[1].mean():.3f})"
        L.append("| " + " | ".join(row) + " |")
    L.append(f"| 参照：第 1 轮 fpg + 投票解码（seed 10–12） | | | | | {get('fpg_band:geo')[0].mean():.3f} |")
    pairs = [("网络输出：逐实例监督（fpi224 − fpr224）", "fpr224_band:net", "fpi224_band:net"),
             ("网络输出：fpi224 对无注意力 baseline", "orig_none:net", "fpi224_band:net"),
             ("网络输出：逐实例 vs 合并距离场（fpi224 − fpd224）", "fpd224_band:net", "fpi224_band:net"),
             ("+ fit：逐实例监督（fpi224 − fpr224）", "fpr224_band:fit", "fpi224_band:fit"),
             ("实例图定框 vs fit（fpi224）", "fpi224_band:fit", "fpi224_band:inst"),
             ("实例图定框 对论文主方法 + fit", "orig_band:fit", "fpi224_band:inst"),
             ("实例图定框 对第 1 轮投票解码", "fpg_band:geo", "fpi224_band:inst"),
             ("band vs box-mask：网络输出", "fpi224_boxmask:net", "fpi224_band:net"),
             ("band vs box-mask：+ fit", "fpi224_boxmask:fit", "fpi224_band:fit"),
             ("band vs box-mask：实例图定框", "fpi224_boxmask:inst", "fpi224_band:inst"),
             ("换均匀图 → 自己的图（fpi224 band）", "fpi224_band:uni", "fpi224_band:net")]
    L += ["", "| 比较 | A | B | Δ F1（胜/负） | 每个 seed 的 Δ | Δ AP50 |", "|---|---|---|---|---|---|"]
    for desc, a_, b_ in pairs:
        pa, pb = get(a_), get(b_)
        p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
        L.append(f"| {desc} | {a_} {pa[0].mean():.3f} | {b_} {pb[0].mean():.3f} | {p['delta_mean']:+.3f}（{p['wins']}/{p['losses']}） | "
                 f"{', '.join(f'{x:+.3f}' for x in p['per_seed_delta'])} | {q['delta_mean']:+.3f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "decode", "report"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"export": cmd_export, "decode": cmd_decode, "report": cmd_report}[a.cmd](a)
