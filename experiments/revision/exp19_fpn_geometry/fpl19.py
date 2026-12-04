"""实验 19 第 6 轮（fpl = fpg + 方向引导的特征联结）：几何导出 + 投票解码（复用 geo19.py）、推理消融、汇总。runs_r2，数据集 2，seed 10–12。

    python fpl19.py geo [--jobs 16]      # geo19 的导出与投票解码，只对 fpl band / boxmask 和 fpg band（第 1 轮，链接进来），seed 10–12 合并验证集选参
    python fpl19.py ablate [--jobs 4]    # fpl：推理时方向等权（__dirU）、去掉同实例亲和度（__voteoff）
    python fpl19.py report               # → results/r6.md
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
geo19.RUNS = RUNS
geo19.SETTINGS = [(DS, PRE, SEEDS)]
geo19.GEO_EXPS = ["ba_fpl_band", "ba_fpl_boxmask", "ba_fpg_band"]


def ablate_one(job):
    import torch
    import ba_common  # noqa: F401
    import train_basic as tb
    import methods.fpl as M
    arm, f, s = job
    run = RUNS / DS / f"{PRE}ba_fpl_{arm}" / geo19.tag(f, s)
    model = M.build(arm, s)
    model.load_state_dict(torch.load(run / "final.pth", map_location=tb.device))
    model.eval(); model.attn_override = None; model.aux = {}
    for mode in ("dirU", "voteoff"):
        out = RUNS / DS / f"{PRE}ba_fpl_{arm}__{mode}" / geo19.tag(f, s)
        if (out / "preds_test.json").exists():
            continue
        model.dir_override = "uniform" if mode == "dirU" else None
        model.vote_override = "off" if mode == "voteoff" else None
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
    ap.add_argument("cmd", choices=["geo", "ablate", "report"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "geo":
        geo19.cmd_export(argparse.Namespace(jobs=4))
        geo19.cmd_decode(argparse.Namespace(jobs=a.jobs))
        return
    if a.cmd == "ablate":
        with Pool(a.jobs) as p:
            p.map(ablate_one, [(arm, f, s) for arm in ("band", "boxmask") for f in range(5) for s in SEEDS])
        print("ablate done", flush=True)
        return
    import report19 as r
    from aggregate_cv import paired
    r.v2.RUNS = RUNS
    gf = json.load(open(RUNS / "geofit_ds2.json"))
    vals = {}

    def get(k):
        if k not in vals:
            arm, kind = k.split(":")
            if kind == "geo":
                vals[k] = (np.array(gf[f"ba_{arm}"]["test"]), np.array(gf[f"ba_{arm}"]["ap50"]))
            elif kind in ("dirU", "voteoff"):
                m = [r.v2.seed_metrics(DS, f"{PRE}ba_{arm}__{kind}", s, None) for s in SEEDS]
                vals[k] = (np.array([x["F1"] for x in m]), np.array([x["AP50"] for x in m]))
            else:
                vals[k] = r.values(DS, PRE, None, SEEDS, k)
        return vals[k]
    rows = [("无注意力 baseline", "orig_none"), ("论文原方法", "orig_band"), ("第 1 轮 fpg（FPN 112 + P4 几何）", "fpg_band"),
            ("fpl = fpg + 方向引导联结", "fpl_band"), ("fpl，box-mask", "fpl_boxmask")]
    L = ["# 实验 19 第 6 轮：前几轮有效的做法 + 方向引导的特征联结（fpl；数据集 2，seed 10–12）", "",
         "测试 F1（5 折合并，3 seeds 均值），括号里 AP50。fit / 投票解码的参数在 seed 10–12 的合并验证集上选（fpg 也重新选）。", "",
         "| 方法 | 测试 band IoU | 网络输出 | A 均匀 | 方向等权 | 去亲和度 | + fit | + 投票解码 |", "|---|---|---|---|---|---|---|---|"]
    for name, arm in rows:
        net = get(f"{arm}:net")
        row = [name, "", f"{net[0].mean():.3f} ({net[1].mean():.3f})", "", "", "", "", ""]
        if arm != "orig_none":
            row[1] = f"{r.band_iou(DS, PRE, arm, SEEDS):.3f}"
            row[3] = f"{get(f'{arm}:uni')[0].mean():.3f}"
            row[6] = f"{get(f'{arm}:fit')[0].mean():.3f}"
        if arm.startswith("fpl"):
            row[4], row[5] = f"{get(f'{arm}:dirU')[0].mean():.3f}", f"{get(f'{arm}:voteoff')[0].mean():.3f}"
        if f"ba_{arm}" in gf:
            row[7] = f"{get(f'{arm}:geo')[0].mean():.3f} ({get(f'{arm}:geo')[1].mean():.3f})"
        L.append("| " + " | ".join(row) + " |")
    pairs = [("网络输出：联结（fpl − fpg）", "fpg_band:net", "fpl_band:net"),
             ("网络输出：fpl 对论文原方法", "orig_band:net", "fpl_band:net"),
             ("网络输出：fpl 对无注意力 baseline", "orig_none:net", "fpl_band:net"),
             ("+ fit：fpl − fpg", "fpg_band:fit", "fpl_band:fit"),
             ("+ 投票解码：fpl − fpg", "fpg_band:geo", "fpl_band:geo"),
             ("fpl + 投票解码 对论文主方法 + fit", "orig_band:fit", "fpl_band:geo"),
             ("band vs box-mask：网络输出", "fpl_boxmask:net", "fpl_band:net"),
             ("band vs box-mask：+ 投票解码", "fpl_boxmask:geo", "fpl_band:geo"),
             ("推理时方向等权 → 自己的方向", "fpl_band:dirU", "fpl_band:net"),
             ("推理时去亲和度 → 自己的亲和度", "fpl_band:voteoff", "fpl_band:net"),
             ("推理时 A 均匀 → 自己的 A", "fpl_band:uni", "fpl_band:net")]
    L += ["", "| 比较（B − A） | A | B | Δ F1（胜/负） | 每个 seed 的 Δ | Δ AP50 |", "|---|---|---|---|---|---|"]
    for desc, a_, b_ in pairs:
        pa, pb = get(a_), get(b_)
        p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
        L.append(f"| {desc} | {a_} {pa[0].mean():.3f} | {b_} {pb[0].mean():.3f} | {p['delta_mean']:+.3f}（{p['wins']}/{p['losses']}） | "
                 f"{', '.join(f'{x:+.3f}' for x in p['per_seed_delta'])} | {q['delta_mean']:+.3f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r6.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
