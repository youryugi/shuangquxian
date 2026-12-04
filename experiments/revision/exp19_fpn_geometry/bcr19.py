"""实验 19 第 7 轮（bcr：band ↔ 框一一对应的特征路由）：推理消融 + 汇总。runs_r2，数据集 2，seed 10–12。

    python bcr19.py ablate [--jobs 4]   # 推理时每格投给自己（__self：没有路由）
    python bcr19.py report              # → results/r7.md
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo19  # noqa: E402

RUNS = HERE / "runs_r2"
DS, PRE, SEEDS = "ds2", "c_", [10, 11, 12]


def ablate_one(job):
    import torch
    import ba_common  # noqa: F401
    import train_basic as tb
    import methods.bcr as M
    arm, f, s = job
    run = RUNS / DS / f"{PRE}ba_bcr_{arm}" / geo19.tag(f, s)
    out = RUNS / DS / f"{PRE}ba_bcr_{arm}__self" / geo19.tag(f, s)
    if (out / "preds_test.json").exists():
        return 0
    model = M.build(arm, s)
    model.load_state_dict(torch.load(run / "final.pth", map_location=tb.device))
    model.eval(); model.attn_override = None; model.aux = {}; model.route_override = "self"
    out.mkdir(parents=True, exist_ok=True)
    for phase in ("val", "test"):
        dsx = tb.PreparedDataset(geo19.DATA / f"{DS}_f{f}_s100_hbatbox", phase, "masks_band")
        preds = {}
        with torch.no_grad():
            for i in range(len(dsx)):
                img, *_, meta = dsx[i]
                preds[meta["stem"]], _ = tb.predict(model, img.unsqueeze(0), meta, 0.001, 50)
        json.dump(preds, open(out / f"preds_{phase}.json", "w"))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ablate", "report"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "ablate":
        with Pool(a.jobs) as p:
            p.map(ablate_one, [(arm, f, s) for arm in ("band", "boxmask") for f in range(5) for s in SEEDS])
        print("ablate done", flush=True)
        return
    import report19 as r
    from aggregate_cv import paired
    r.v2.RUNS = RUNS
    vals = {}

    def get(k):
        if k not in vals:
            arm, kind = k.split(":")
            if kind == "self":
                m = [r.v2.seed_metrics(DS, f"{PRE}ba_{arm}__self", s, None) for s in SEEDS]
                vals[k] = (np.array([x["F1"] for x in m]), np.array([x["AP50"] for x in m]))
            else:
                vals[k] = r.values(DS, PRE, None, SEEDS, k)
        return vals[k]
    rows = [("无注意力 baseline", "orig_none"), ("论文原方法", "orig_band"), ("第 5 轮方向采样（dga，局部联结）", "dga_band"),
            ("bcr：方向联结 + 送到自己的框中心", "bcr_band"), ("bcr，box-mask", "bcr_boxmask")]
    L = ["# 实验 19 第 7 轮：band ↔ 框一一对应的特征路由（bcr；数据集 2，seed 10–12）", "",
         "测试 F1（5 折合并，3 seeds 均值），括号里 AP50。路由特征经零初始化的 1×1 加到检测特征上（初始时与论文原方法逐参数相同）。", "",
         "| 方法 | 网络输出 | A 均匀 | 每格投给自己（无路由） | + fit |", "|---|---|---|---|---|"]
    for name, arm in rows:
        net = get(f"{arm}:net")
        row = [name, f"{net[0].mean():.3f} ({net[1].mean():.3f})", "", "", ""]
        if arm != "orig_none":
            row[2] = f"{get(f'{arm}:uni')[0].mean():.3f}"
            row[4] = f"{get(f'{arm}:fit')[0].mean():.3f}"
        if arm.startswith("bcr"):
            row[3] = f"{get(f'{arm}:self')[0].mean():.3f}"
        L.append("| " + " | ".join(row) + " |")
    pairs = [("路由到自己的框 vs 局部联结（bcr − dga）", "dga_band:net", "bcr_band:net"),
             ("bcr 对论文原方法", "orig_band:net", "bcr_band:net"),
             ("bcr 对无注意力 baseline", "orig_none:net", "bcr_band:net"),
             ("推理时去掉路由 → 自己的路由", "bcr_band:self", "bcr_band:net"),
             ("推理时 A 均匀 → 自己的 A", "bcr_band:uni", "bcr_band:net"),
             ("band vs box-mask：网络输出", "bcr_boxmask:net", "bcr_band:net"),
             ("+ fit：bcr 对论文主方法", "orig_band:fit", "bcr_band:fit")]
    L += ["", "| 比较（B − A），网络输出除非注明 | A | B | Δ F1（胜/负） | 每个 seed 的 Δ | Δ AP50 |", "|---|---|---|---|---|---|"]
    for desc, a_, b_ in pairs:
        pa, pb = get(a_), get(b_)
        p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
        L.append(f"| {desc} | {a_} {pa[0].mean():.3f} | {b_} {pb[0].mean():.3f} | {p['delta_mean']:+.3f}（{p['wins']}/{p['losses']}） | "
                 f"{', '.join(f'{x:+.3f}' for x in p['per_seed_delta'])} | {q['delta_mean']:+.3f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r7.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
