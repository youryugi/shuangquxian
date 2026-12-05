"""实验 19 第 5 轮（band 引导的特征联结）：推理消融、方向场精度、汇总。在 v2 工作副本的 exp19_fpn_geometry/ 下运行（runs_r2）。

    python link19.py ablate [--jobs 4]   # 每个 run：方向换成等权（__dirU）、去掉同实例亲和度（__voteoff）重新推理；测试集方向场 / 顶点精度
    python link19.py report              # → results/r5.md

方向场精度（测试集，真值 band 格，归属同第 1 轮）：预测切线与所属 HBAT 曲线在这一格切线的夹角（度，按 180° 取模），每个 run 取中位数；
顶点误差同第 1 轮 geo_quality（这一格投票的顶点与所属曲线顶点的距离，每条曲线取中位数）。
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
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
ABL = {"dva_band": ("dirU", "voteoff"), "dga_band": ("dirU",), "iva_band": ("voteoff",), "dva_boxmask": ("dirU", "voteoff")}
GEO_ARMS = ["dva_band", "dga_band", "iva_band", "iso_band", "dva_boxmask"]


def tag(f, s):
    return f"f{f}_seed{s}"


def ablate_one(job):
    import torch
    import ba_common  # noqa: F401
    import train_basic as tb
    import geo19
    from methods._geo19 import curve_dydx
    arm, f, s = job
    method, sup = arm.split("_")
    run = RUNS / DS / f"{PRE}ba_{arm}" / tag(f, s)
    M = importlib.import_module(f"methods.{method}")
    model = M.build(sup, s)
    model.load_state_dict(torch.load(run / "final.pth", map_location=tb.device))
    model.eval(); model.attn_override = None; model.aux = {}
    data_dir = DATA / f"{DS}_f{f}_s100_hbatbox"
    for mode in ABL.get(arm, ()):
        out_dir = RUNS / DS / f"{PRE}ba_{arm}__{mode}" / tag(f, s)
        if (out_dir / "preds_test.json").exists():
            continue
        model.dir_override = "uniform" if mode == "dirU" else None
        model.vote_override = "off" if mode == "voteoff" else None
        out_dir.mkdir(parents=True, exist_ok=True)
        for phase in ("val", "test"):
            dsx = tb.PreparedDataset(data_dir, phase, "masks_band")
            preds = {}
            with torch.no_grad():
                for i in range(len(dsx)):
                    img, *_, meta = dsx[i]
                    preds[meta["stem"]], _ = tb.predict(model, img.unsqueeze(0), meta, 0.001, 50)
            json.dump(preds, open(out_dir / f"preds_{phase}.json", "w"))
    model.dir_override = model.vote_override = None
    # 测试集方向场 / 顶点精度（几何头在 f3 上，与检测输入同一次前向）
    dsx = tb.PreparedDataset(data_dir, "test", "masks_band")
    ang, apex = [], []
    with torch.no_grad():
        for i in range(len(dsx)):
            img, *_, meta = dsx[i]
            x = img.unsqueeze(0).to(tb.device)
            _, xx = model.down1(x); _, xx = model.down2(xx); f3, _ = model.down3(xx)
            geo = model.g19_geo(f3)[0].float().cpu().numpy()
            cs, ys, xs, own = geo19.gt_curves(DS, f, "test", meta["stem"])
            for k, c in enumerate(cs):
                sel = own == k
                if sel.sum() < 3:
                    continue
                y, x_ = ys[sel], xs[sel]
                cx = (x_ + 0.5) * 4
                gt_ang = np.degrees(np.arctan(curve_dydx(cx - c["xv"], c["yv"], c["s"])))
                pr_ang = np.degrees(np.arctan2(geo[4, y, x_], geo[3, y, x_]))
                dd = np.abs((pr_ang - gt_ang + 90) % 180 - 90)
                ang.extend(dd.tolist())
                vx = np.median(cx + geo[0, y, x_] * 32); vy = np.median((y + 0.5) * 4 + geo[1, y, x_] * 32)
                apex.append(math.hypot(vx - c["xv"], vy - c["yv"]))
    q = {"angle_med": float(np.median(ang)) if ang else None, "apex_med": float(np.median(apex)) if apex else None}
    json.dump(q, open(run / "geo_quality.json", "w"))
    return q


def cmd_ablate(a):
    jobs = [(arm, f, s) for arm in GEO_ARMS for f in range(5) for s in SEEDS]
    with Pool(a.jobs) as p:
        p.map(ablate_one, jobs)
    print("ablate done", flush=True)


def cmd_report(a):
    import report19 as r
    from aggregate_cv import paired
    r.v2.RUNS = RUNS
    vals = {}

    def get(k):
        if k not in vals:
            arm, kind = k.split(":")
            if kind in ("dirU", "voteoff"):
                m = [r.v2.seed_metrics(DS, f"{PRE}ba_{arm}__{kind}", s, None) for s in SEEDS]
                vals[k] = (np.array([x["F1"] for x in m]), np.array([x["AP50"] for x in m]))
            else:
                vals[k] = r.values(DS, PRE, None, SEEDS, k)
        return vals[k]

    def gq(arm):
        qs = [json.load(open(RUNS / DS / f"{PRE}ba_{arm}" / tag(f, s) / "geo_quality.json")) for s in SEEDS for f in range(5)]
        return np.mean([q["angle_med"] for q in qs if q["angle_med"] is not None]), np.mean([q["apex_med"] for q in qs if q["apex_med"] is not None])
    rows = [("无注意力 baseline", "orig_none"), ("论文原方法", "orig_band"), ("固定网格聚合（iso）", "iso_band"),
            ("方向采样（dga）", "dga_band"), ("同实例亲和度（iva）", "iva_band"), ("方向 + 同实例（dva）", "dva_band"),
            ("dva，box-mask", "dva_boxmask")]
    L = ["# 实验 19 第 5 轮：band 引导的特征联结（方向场 → 方向采样 → 特征聚合；数据集 2，seed 10–12）", "",
         "测试 F1（5 折合并，3 seeds 均值），括号里 AP50。联结特征经零初始化的 1×1 加到检测特征上（初始时与论文原方法逐参数相同）。",
         "推理消融：A 均匀 = 注意力图换成每张图的均值；方向等权 = 8 个方向等权；去亲和度 = 同实例权重置 1。方向误差 = 测试集 band 格上预测切线与 HBAT 曲线切线的夹角中位数。", "",
         "| 方法 | 方向误差（度） | 顶点误差 px | 网络输出 | A 均匀 | 方向等权 | 去亲和度 | + fit |", "|---|---|---|---|---|---|---|---|"]
    for name, arm in rows:
        net = get(f"{arm}:net")
        row = [name, "", "", f"{net[0].mean():.3f} ({net[1].mean():.3f})", "", "", "", ""]
        if arm != "orig_none":
            row[4] = f"{get(f'{arm}:uni')[0].mean():.3f}"
            row[7] = f"{get(f'{arm}:fit')[0].mean():.3f}"
        if arm in GEO_ARMS:
            ga, gp = gq(arm); row[1], row[2] = f"{ga:.1f}", f"{gp:.1f}"
        for i, mode in ((5, "dirU"), (6, "voteoff")):
            if mode in ABL.get(arm, ()):
                row[i] = f"{get(f'{arm}:{mode}')[0].mean():.3f}"
        L.append("| " + " | ".join(row) + " |")
    pairs = [("方向采样 vs 固定网格（dga − iso）", "iso_band:net", "dga_band:net"),
             ("同实例亲和度（dva − dga）", "dga_band:net", "dva_band:net"),
             ("方向（dva − iva）", "iva_band:net", "dva_band:net"),
             ("亲和度、没有方向（iva − iso）", "iso_band:net", "iva_band:net"),
             ("固定网格聚合本身（iso − 论文原方法）", "orig_band:net", "iso_band:net"),
             ("dva 对论文原方法", "orig_band:net", "dva_band:net"),
             ("dva 对无注意力 baseline", "orig_none:net", "dva_band:net"),
             ("dva band vs box-mask", "dva_boxmask:net", "dva_band:net"),
             ("推理时方向等权 → 自己的方向（dva）", "dva_band:dirU", "dva_band:net"),
             ("推理时去亲和度 → 自己的亲和度（dva）", "dva_band:voteoff", "dva_band:net"),
             ("推理时方向等权 → 自己的方向（dga）", "dga_band:dirU", "dga_band:net"),
             ("推理时 A 均匀 → 自己的 A（dva）", "dva_band:uni", "dva_band:net"),
             ("+ fit：dva 对论文主方法", "orig_band:fit", "dva_band:fit"),
             ("+ fit：dga − iso", "iso_band:fit", "dga_band:fit")]
    L += ["", "| 比较（B − A），网络输出除非注明 | A | B | Δ F1（胜/负） | 每个 seed 的 Δ | Δ AP50 |", "|---|---|---|---|---|---|"]
    for desc, a_, b_ in pairs:
        pa, pb = get(a_), get(b_)
        p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
        L.append(f"| {desc} | {a_} {pa[0].mean():.3f} | {b_} {pb[0].mean():.3f} | {p['delta_mean']:+.3f}（{p['wins']}/{p['losses']}） | "
                 f"{', '.join(f'{x:+.3f}' for x in p['per_seed_delta'])} | {q['delta_mean']:+.3f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r5.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ablate", "report"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"ablate": cmd_ablate, "report": cmd_report}[a.cmd](a)
