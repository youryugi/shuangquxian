"""实验 19：Geometry Head 的导出、几何质量、投票解码（geofit）。在 v2 工作副本的 exp19_fpn_geometry/ 下运行。

    python geo19.py export  [--jobs 4]     # 每个有几何头的 run：val / test 的几何图 → runs/cache/<exp>/<tag>/geo_<phase>.npz
    python geo19.py quality                # 测试集几何质量（只看几何头本身）→ results/geo_quality.md
    python geo19.py decode  [--jobs 30]    # 投票解码的参数网格，合并验证集选参 → runs/geofit_<ds>.json
    python geo19.py report                 # 主表 + 配对比较 → results/r1.md

几何质量：测试集每条有 HBAT 参数的双曲线，取它自己的真值 band 格（与训练目标相同的归属规则），用这些格的预测投票（顶点 = 投票的中位数、
slope = 预测 slope 的中位数），和标注比：顶点误差（px，输入 224 坐标）、|log slope 比|。格是真值给的，所以这里只量几何头，不量区域图。

投票解码（geofit，推理时，不再训练）：对每个分数 ≥ s_seed 的检测（与 fit 相同的种子），
  1. 区域图（56 或 112）面积插值到 56×56，≥ t 的格算 band 格；每格投票到 顶点 = 格中心 + (dx, dy)·32；
  2. 检测框内 band 格投票的加权（区域图概率）中位数 = 初始顶点；
  3. 全图 band 格里投票落在初始顶点 r px 内的 = 这条双曲线的格（可以在框外：两翼）；用它们的投票均值更新顶点，再选一次；
  4. 框：kind = cells → 这些格的外接框；kind = curve → 顶点 + slope（格的中位数）+ 格的水平范围画曲线，厚度 = 每列格数的中位数 × 4 px；
  5. mode = union / replace 与检测框合并；最后 NMS（None / 0.5 / 0.7）。少于 3 个格的检测不动。
参数网格（开跑前定）：t ∈ {0.3, 0.5, 0.7}，s_seed ∈ {0.1, 0.3}，r ∈ {8, 16}，kind ∈ {cells, curve}，mode ∈ {union, replace}，NMS ∈ {None, 0.5, 0.7}；
每个来源在合并验证集上（10 seeds 的平均 F1）选一组，测试集不参与。
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp15_band_attention"))
sys.path.insert(0, str(REV / "exp12_split_v2"))
sys.path.insert(0, str(REV / "shared"))
RUNS = HERE / "runs"
DATA = REV / "shared" / "datasets"
SETTINGS = [("ds1", "d1_s224_", list(range(10))), ("ds2", "c_", list(range(10, 20))), ("ds1old", "d1old_", list(range(10, 20)))]
PEEK = __import__("os").environ.get("PEEK") == "1"     # 预览：只用 IWAC1 先跑完的 seed 10–14（数据集 2 / 数据集 1 旧标注）
if PEEK:
    SETTINGS = [("ds2", "c_", list(range(10, 15))), ("ds1old", "d1old_", list(range(10, 15)))]
GEO_EXPS = ["ba_fpg_band", "ba_fpg_boxmask", "ba_ogeo_band", "ba_ogeo_boxmask"]
GRID = list(itertools.product((0.3, 0.5, 0.7), (0.1, 0.3), (8.0, 16.0), ("cells", "curve"), ("union", "replace"), (None, 0.5, 0.7)))
OFF = 32.0


def tag(f, s):
    return f"f{f}_seed{s}"


# ───────────────────────── 导出 ─────────────────────────
def export_one(job):
    import torch
    import ba_common  # noqa: F401
    import train_basic as tb
    ds, pre, exp, f, s = job
    run, cache = RUNS / ds / (pre + exp) / tag(f, s), RUNS / "cache" / (pre + exp) / tag(f, s)
    if (cache / "geo_test.npz").exists():
        return 0
    _, method, arm = exp.split("_")
    M = importlib.import_module(f"methods.{method}")
    model = M.build(arm, s)
    model.load_state_dict(torch.load(run / "final.pth", map_location=tb.device))
    model.eval(); model.attn_override = None; model.aux = {}
    data_dir = DATA / f"{ds}_f{f}_s100_hbatbox"
    n_bad = 0
    for phase in ("val", "test"):
        dsx = tb.PreparedDataset(data_dir, phase, "masks_band")
        ref = json.load(open(cache / f"dets_{phase}.json"))
        geo = {}
        with torch.no_grad():
            for i in range(len(dsx)):
                img, *_, meta = dsx[i]
                dets, _ = tb.predict(model, img.unsqueeze(0), meta, 0.001, 50)
                # 自检：重新推理的检测与训练时缓存的一致（同一权重、同一输入）
                if len(dets) != len(ref[meta["stem"]]) or (len(dets) and np.abs(np.array(dets[:5]) - np.array(ref[meta["stem"]][:5])).max() > 1e-2):
                    n_bad += 1
                geo[meta["stem"]] = model.last_geo[0].float().cpu().numpy().astype(np.float16)
        np.savez_compressed(cache / f"geo_{phase}.npz", **geo)
    return n_bad


def cmd_export(a):
    jobs = [(ds, pre, e, f, s) for ds, pre, seeds in SETTINGS for e in GEO_EXPS for f in range(5) for s in seeds]
    with Pool(a.jobs) as p:
        bad = p.map(export_one, jobs, chunksize=4)
    print(f"export done: {len(jobs)} runs, 检测与缓存不一致的图 {sum(bad)}", flush=True)


# ───────────────────────── 真值曲线（测试集） ─────────────────────────
_ANN = {}


def gt_curves(ds, f, phase, stem):
    """有 HBAT 参数的曲线（输入坐标）与它们的 band 格（56×56，归属与训练目标相同）。"""
    from methods import _geo19  # noqa: F401  （把 tools/annotation 加进 sys.path）
    import hbat
    d = DATA / f"{ds}_f{f}_s100_hbatbox"
    if (ds, f) not in _ANN:
        man = json.load(open(d / "manifest.json", encoding="utf-8"))
        _ANN[(ds, f)] = (json.load(open(d / "gt_boxes.json", encoding="utf-8")), json.load(open(man["hbat_json"], encoding="utf-8")))
    gtall, ann = _ANN[(ds, f)]
    g = gtall[phase][stem]
    sx, sy = 224 / g["width"], 224 / g["height"]
    cs = []
    for o in ann.get(g["band_key"], []) if g.get("band_key") else []:
        o = hbat.normalize_obj(o)
        if hbat.has_band(o):
            cs.append(dict(xv=o["x_vertex"] * sx, yv=o["y_vertex"] * sy, s=o["slope"] * sy / sx, w=max(2.0, o["span"]) / 2 * sx,
                           th=o["thickness"] * sy, tail=o["tail"] * sy))
    m = cv2.imread(str(d / "masks_band" / phase / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (224, 224), interpolation=cv2.INTER_NEAREST) if m.shape != (224, 224) else m
    m56 = cv2.resize((m > 127).astype(np.float32), (56, 56), interpolation=cv2.INTER_AREA) > 0.5
    ys, xs = np.nonzero(m56)
    own = np.full(len(ys), -1)
    if cs and len(ys):
        from methods._geo19 import curve_y
        cx, cy = (xs + 0.5) * 4, (ys + 0.5) * 4
        dd = np.full((len(cs), len(ys)), np.inf)
        for k, c in enumerate(cs):
            xx = np.clip(cx, c["xv"] - c["w"], c["xv"] + c["w"])
            dd[k] = np.hypot(cx - xx, cy - curve_y(xx - c["xv"], c["yv"], c["s"]))
        own = dd.argmin(0)
        lim = np.array([cs[k]["th"] / 2 + cs[k]["tail"] + 6 for k in own])
        own[dd[own, np.arange(len(ys))] > lim] = -1
    return cs, ys, xs, own


def quality_one(job):
    ds, pre, exp, f, s = job
    z = np.load(RUNS / "cache" / (pre + exp) / tag(f, s) / "geo_test.npz")
    ap, sl = [], []
    for stem in z.files:
        g = z[stem].astype(np.float32)
        cs, ys, xs, own = gt_curves(ds, f, "test", stem)
        for k, c in enumerate(cs):
            sel = own == k
            if sel.sum() < 3:
                continue
            y, x = ys[sel], xs[sel]
            vx = np.median((x + 0.5) * 4 + g[0, y, x] * OFF); vy = np.median((y + 0.5) * 4 + g[1, y, x] * OFF)
            ap.append(math.hypot(vx - c["xv"], vy - c["yv"]))
            sl.append(abs(float(np.median(g[2, y, x])) - math.log(max(c["s"], 1e-2))))
    return (ds, exp, s), (ap, sl)


def cmd_quality(a):
    jobs = [(ds, pre, e, f, s) for ds, pre, seeds in SETTINGS for e in GEO_EXPS for f in range(5) for s in seeds]
    with Pool(a.jobs) as p:
        res = p.map(quality_one, jobs, chunksize=4)
    acc = {}
    for (ds, e, s), (ap, sl) in res:
        d = acc.setdefault((ds, e), {}).setdefault(s, ([], []))
        d[0].extend(ap); d[1].extend(sl)
    L = ["# 实验 19：几何头质量（测试集，真值 band 格上的投票）", "",
         "每条有 HBAT 参数的双曲线：顶点 = 它自己真值 band 格的投票中位数，slope = 预测 log slope 的中位数；与标注比。",
         "每个 seed 取全部曲线（5 折合并）的中位数，再对 10 seeds 平均（± 标准差）。boxmask arm 训练时用的是框反推的伪曲线，这里仍和 HBAT 标注比。", "",
         "| 设置 | 来源 | 曲线数 / seed | 顶点误差 px | \\|log slope 比\\| |", "|---|---|---|---|---|"]
    for ds, _, _ in SETTINGS:
        for e in GEO_EXPS:
            d = acc.get((ds, e), {})
            if not d:
                continue
            apm = [np.median(v[0]) for v in d.values()]; slm = [np.median(v[1]) for v in d.values()]
            n = np.mean([len(v[0]) for v in d.values()])
            L.append(f"| {ds} | {e} | {n:.0f} | {np.mean(apm):.2f} ± {np.std(apm):.2f} | {np.mean(slm):.3f} ± {np.std(slm):.3f} |")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"geo_quality{'_peek' if PEEK else ''}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ───────────────────────── 投票解码 ─────────────────────────
def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def nms(dets, thr):
    if thr is None:
        return dets
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(box_iou(d, k) <= thr for k in keep):
            keep.append(d)
    return keep


def wmedian(v, w):
    o = np.argsort(v); c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def members(A56, g, box, t, r):
    """一个检测（输入坐标框）→ 它的格 (ys, xs) 与顶点、slope；不够 3 格返回 None。"""
    on = A56 >= t
    ys, xs = np.nonzero(on)
    if len(ys) < 3:
        return None
    cx, cy = (xs + 0.5) * 4, (ys + 0.5) * 4
    vx, vy = cx + g[0, ys, xs] * OFF, cy + g[1, ys, xs] * OFF
    w = A56[ys, xs].astype(np.float64)
    inb = (cx >= box[0]) & (cx <= box[2]) & (cy >= box[1]) & (cy <= box[3])
    if inb.sum() < 3:
        return None
    ax, ay = wmedian(vx[inb], w[inb]), wmedian(vy[inb], w[inb])
    for _ in range(2):
        sel = np.hypot(vx - ax, vy - ay) <= r
        if sel.sum() < 3:
            return None
        ax, ay = float(np.average(vx[sel], weights=w[sel])), float(np.average(vy[sel], weights=w[sel]))
    return ys[sel], xs[sel], ax, ay, float(np.exp(np.median(g[2, ys[sel], xs[sel]])))


def member_box(m, kind):
    from methods._geo19 import curve_y
    ys, xs, ax, ay, s = m
    x1, x2 = xs.min() * 4.0, (xs.max() + 1) * 4.0
    if kind == "cells":
        return x1, ys.min() * 4.0, x2, (ys.max() + 1) * 4.0
    th = 4.0 * float(np.median(np.bincount(xs)[np.unique(xs)]))
    far = max(abs(x1 - ax), abs(x2 - ax))
    return x1, ay - th / 2, x2, float(curve_y(far, ay, s)) + th / 2


def decode_one(job):
    """一个来源、一个 run、一个 phase：全部参数组的检测 {config_index: {stem: dets}} → 只返回 (scores, tps, n) 以省内存。"""
    import evaluate as ev
    ds, pre, exp, f, s, phase = job
    c = RUNS / "cache" / (pre + exp) / tag(f, s)
    dets = json.load(open(c / f"dets_{phase}.json")); metas = json.load(open(c / f"meta_{phase}.json"))
    attn = np.load(c / f"attn_{phase}.npz"); geo = np.load(c / f"geo_{phase}.npz")
    gt = json.load(open(DATA / f"{ds}_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))[phase]
    A56s, Gs = {}, {}
    for stem in dets:
        A = attn[stem].astype(np.float32)
        A56s[stem] = cv2.resize(A, (56, 56), interpolation=cv2.INTER_AREA) if A.shape != (56, 56) else A
        Gs[stem] = geo[stem].astype(np.float32)
    # 每个 (t, s_seed, r) 先算格（与 kind / mode / NMS 无关）
    memo = {}
    for t, s_seed, r in {(c_[0], c_[1], c_[2]) for c_ in GRID}:
        for stem, dd in dets.items():
            sx, sy = metas[stem]["scale"]
            for i, d in enumerate(dd):
                if d[4] < s_seed:
                    continue
                key = (t, r, stem, i)
                if key not in memo:
                    memo[key] = members(A56s[stem], Gs[stem], (d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy), t, r)
    out = []
    for ci, (t, s_seed, r, kind, mode, nt) in enumerate(GRID):
        preds = {}
        for stem, dd in dets.items():
            sx, sy = metas[stem]["scale"]
            new = []
            for i, d in enumerate(dd):
                m = memo.get((t, r, stem, i)) if d[4] >= s_seed else None
                if m is None:
                    new.append(list(d)); continue
                bx = member_box(m, kind)
                x1, y1, x2, y2 = d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy
                nb = bx if mode == "replace" else (min(x1, bx[0]), min(y1, bx[1]), max(x2, bx[2]), max(y2, bx[3]))
                nb = (max(0.0, nb[0]), max(0.0, nb[1]), min(224.0, nb[2]), min(224.0, nb[3]))
                new.append([nb[0] / sx, nb[1] / sy, nb[2] / sx, nb[3] / sy, float(d[4])])
            preds[stem] = nms(new, nt)
        pipe = ev.collect(preds, {k: v for k, v in gt.items() if v.get("category") == "pipe"}) if (ds == "ds1" and phase == "test") else None
        out.append((ev.collect(preds, gt), pipe))
    return job, out


def cmd_decode(a):
    import evaluate as ev
    for ds, pre, seeds in SETTINGS:
        res = {}
        jobs = [(ds, pre, e, f, s, ph) for e in GEO_EXPS for f in range(5) for s in seeds for ph in ("val", "test")]
        with Pool(a.jobs) as p:
            for job, out in p.imap_unordered(decode_one, jobs, chunksize=2):
                res[job] = out
        summary = {}
        for e in GEO_EXPS:
            per = {}       # config → [(val F1, test F1, AP50) per seed]
            for ci in range(len(GRID)):
                rows = []
                for s in seeds:
                    cat = lambda ph, j=0: [res[(ds, pre, e, f, s, ph)][ci][j] for f in range(5)]  # noqa: E731
                    pool = lambda xs: (np.concatenate([x[0] for x in xs]), np.concatenate([x[1] for x in xs]), sum(x[2] for x in xs))  # noqa: E731
                    conf, vf1 = ev.select_conf(*pool(cat("val")))
                    ts, tt, tn = pool(cat("test"))
                    row = [float(vf1), float(ev.prf_at(ts, tt, tn, conf)["F1"]), float(ev.ap50(ts, tt, tn))]
                    if ds == "ds1":
                        ps, pt, pn = pool(cat("test", 1))
                        row += [float(ev.prf_at(ps, pt, pn, conf)["F1"]), float(ev.ap50(ps, pt, pn))]
                    rows.append(tuple(row))
                per[ci] = rows
            best = max(per, key=lambda ci: np.mean([r[0] for r in per[ci]]))
            summary[e] = dict(config=list(GRID[best]), val=[r[0] for r in per[best]], test=[r[1] for r in per[best]],
                              ap50=[r[2] for r in per[best]], seeds=seeds,
                              test_pipe=[r[3] for r in per[best]] if ds == "ds1" else None,
                              ap50_pipe=[r[4] for r in per[best]] if ds == "ds1" else None,
                              top5=[(list(GRID[ci]), float(np.mean([r[0] for r in per[ci]]))) for ci in sorted(per, key=lambda ci: -np.mean([r[0] for r in per[ci]]))[:5]])
            print(ds, e, GRID[best], f"val {np.mean(summary[e]['val']):.3f} test {np.mean(summary[e]['test']):.3f}", flush=True)
        json.dump(summary, open(RUNS / f"geofit_{'peek_' if PEEK else ''}{ds}.json", "w"), indent=1)
    print("decode done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "quality", "decode"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"export": cmd_export, "quality": cmd_quality, "decode": cmd_decode}[a.cmd](a)
