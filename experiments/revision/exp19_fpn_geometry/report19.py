"""实验 19 第 1 轮汇总（在 v2 工作副本的 exp19_fpn_geometry/ 下运行，训练、fit、geo19.py decode 之后）。

    python report19.py      # → results/r1.md、results/r1.json

F1：5 折合并、合并验证集选阈值、IoU 0.5；数据集 1 新标注主看 pipe（阈值仍在全部类别的验证集上选），全部类别另报。
Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。fit / geofit 的参数各自在合并验证集上选（测试集不参与）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp12_split_v2"))
sys.path.insert(0, str(REV / "exp1_basic"))
import eval_v2 as v2  # noqa: E402
from aggregate_cv import paired  # noqa: E402

v2.RUNS = HERE / "runs"
S0, S1 = list(range(10)), list(range(10, 20))
SETTINGS = [("数据集 1 新标注，pipe", "ds1", "d1_s224_", "pipe", S0), ("数据集 2", "ds2", "c_", None, S1),
            ("数据集 1 旧标注", "ds1old", "d1old_", None, S1), ("数据集 1 新标注，全部类别（另报）", "ds1", "d1_s224_", None, S0)]
PEEK = __import__("os").environ.get("PEEK") == "1"
if PEEK:
    SETTINGS = [("数据集 2", "ds2", "c_", None, list(range(10, 15))), ("数据集 1 旧标注", "ds1old", "d1old_", None, list(range(10, 15)))]
GF = "geofit_peek_" if PEEK else "geofit_"
ARMS = ["orig_none", "orig_boxmask", "orig_band", "ogeo_boxmask", "ogeo_band", "fpr_boxmask", "fpr_band", "fpg_boxmask", "fpg_band"]
NAMES = {"orig": "原注意力头", "ogeo": "原头 + Geometry", "fpr": "FPN Region", "fpg": "FPN Region + Geometry"}
GEO = {"ogeo_band", "ogeo_boxmask", "fpg_band", "fpg_boxmask"}
# 配对比较（开跑前定）：(说明, A, B)；key = <arm>[:net|:fit|:geo|:uni]
PAIRS = [
    ("主比较：新设计 + fit 对论文主方法 + fit", "orig_band:fit", "fpg_band:fit"),
    ("主比较：新设计 + 投票解码 对论文主方法 + fit", "orig_band:fit", "fpg_band:geo"),
    ("FPN 单独（都 + fit）", "orig_band:fit", "fpr_band:fit"),
    ("几何监督（FPN 上，都 + fit）", "fpr_band:fit", "fpg_band:fit"),
    ("几何监督（原头上，都 + fit）", "orig_band:fit", "ogeo_band:fit"),
    ("投票解码 vs fit（FPN + Geometry）", "fpg_band:fit", "fpg_band:geo"),
    ("band vs box-mask：FPN + Geometry + fit", "fpg_boxmask:fit", "fpg_band:fit"),
    ("band vs box-mask：FPN + Geometry + 投票解码", "fpg_boxmask:geo", "fpg_band:geo"),
    ("band vs box-mask：FPN Region + fit", "fpr_boxmask:fit", "fpr_band:fit"),
    ("网络输出：FPN + Geometry 对无注意力 baseline", "orig_none:net", "fpg_band:net"),
    ("网络输出：FPN + Geometry 对论文主方法", "orig_band:net", "fpg_band:net"),
    ("网络输出：推理时换均匀图 → 自己的图（FPN + Geometry）", "fpg_band:uni", "fpg_band:net"),
    ("网络输出：band vs box-mask（FPN + Geometry）", "fpg_boxmask:net", "fpg_band:net"),
]


def values(ds, pre, cat, seeds, key):
    arm, kind = key.split(":")
    if kind == "geo":
        g = json.load(open(v2.RUNS / f"{GF}{ds}.json"))[f"ba_{arm}"]
        assert g["seeds"] == seeds
        f1 = g["test_pipe"] if cat == "pipe" else g["test"]
        ap = g["ap50_pipe"] if cat == "pipe" else g["ap50"]
        return np.array(f1), np.array(ap)
    exp = pre + "ba_" + arm + {"net": "", "fit": "_fitbox", "uni": "__uniform"}[kind]
    m = [v2.seed_metrics(ds, exp, s, cat) for s in seeds]
    return np.array([x["F1"] for x in m]), np.array([x["AP50"] for x in m])


def band_iou(ds, pre, arm, seeds):
    out = []
    for s in seeds:
        out.append(np.mean([json.load(open(v2.RUNS / ds / f"{pre}ba_{arm}" / f"f{f}_seed{s}" / "run_info.json"))["attn_band_iou"]["test"] for f in range(5)]))
    return float(np.mean(out))


def chosen(ds, pre, arm, kind):
    if kind == "fit":
        c = json.load(open(v2.RUNS / f"bandbox_{ds}" / "chosen.json"))[f"{pre}ba_{arm}_fitbox"]
        return c["config"], c["val_F1_mean"]
    g = json.load(open(v2.RUNS / f"{GF}{ds}.json"))[f"ba_{arm}"]
    return g["config"], float(np.mean(g["val"]))


def fmt(x):
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


def main():
    L = ["# 实验 19 第 1 轮：多尺度 Region Head（FPN）× Geometry Head" + ("（预览：seed 10–14）" if PEEK else ""), "",
         "F1@IoU0.5（5 折合并，合并验证集选阈值，10 seeds 的均值 ± 标准差）；AP50 在括号里。band IoU = 测试集预测图（面积插值到 56×56、阈值 0.5）与真值 band。",
         "fit = 沿预测区域图拟合双曲线定框（实验 16 的网格）；geofit = 几何头投票解码（geo19.py）。两者的参数都在合并验证集上选。", ""]
    J = {}
    for title, ds, pre, cat, seeds in SETTINGS:
        L += [f"## {title}（seed {seeds[0]}–{seeds[-1]}）", "",
              "| 区域头 | 监督 | 测试 band IoU | 网络输出 | 换均匀图 | + fit | + geofit | fit / geofit 选中的参数（验证 F1） |",
              "|---|---|---|---|---|---|---|---|"]
        cache = {}

        def get(key):
            if key not in cache:
                cache[key] = values(ds, pre, cat, seeds, key)
            return cache[key]
        for arm in ARMS:
            head, sup = arm.split("_")
            net = get(f"{arm}:net")
            row = [NAMES[head] if sup != "none" else "—（无注意力）", sup, "", f"{fmt(net[0])} ({net[1].mean():.3f})", "", "", "", ""]
            if sup != "none":
                row[2] = f"{band_iou(ds, pre, arm, seeds):.3f}"
                u = get(f"{arm}:uni"); row[4] = f"{u[0].mean():.3f}"
                fi = get(f"{arm}:fit"); row[5] = f"{fmt(fi[0])} ({fi[1].mean():.3f})"
                cf, vf = chosen(ds, pre, arm, "fit")
                ch = f"fit {tuple(cf)}（{vf:.3f}）"
                if arm in GEO:
                    ge = get(f"{arm}:geo"); row[6] = f"{fmt(ge[0])} ({ge[1].mean():.3f})"
                    cg, vg = chosen(ds, pre, arm, "geo")
                    ch += f"；geofit {tuple(cg)}（{vg:.3f}）"
                row[7] = ch
            L.append("| " + " | ".join(row) + " |")
        L += ["", "| 比较 | A | B | Δ F1 [95% CI] | 胜/负 | Δ AP50 |", "|---|---|---|---|---|---|"]
        J[title] = {}
        for desc, a, b in PAIRS:
            pa, pb = get(a), get(b)
            p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
            J[title][desc] = p
            star = " **" if p["ci95"][0] > 0 else (" *（负）*" if p["ci95"][1] < 0 else "")
            L.append(f"| {desc} | {a} {pa[0].mean():.3f} | {b} {pb[0].mean():.3f} | {p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]{star} | "
                     f"{p['wins']}/{p['losses']} | {q['delta_mean']:+.3f} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / ("r1_peek.md" if PEEK else "r1.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(J, open(HERE / "results" / ("r1_peek.json" if PEEK else "r1.json"), "w"), ensure_ascii=False, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
