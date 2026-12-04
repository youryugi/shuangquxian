"""实验 19 第 1 轮的设计检查（在 v2 工作副本的 exp19_fpn_geometry/ 下运行，geo19.py decode 之后）。

    python check19.py [--jobs 30]   # → results/check_r1.md

(a) 几何打乱：投票解码用"同一 run 里另一张图"的几何图（区域图不变），参数网格与 geofit 相同、合并验证集重新选——去掉几何信息、保留它的分布。
(b) 邻近分组：不用投票，检测框外扩 e px（e ∈ {8, 16, 32}）内的 band 格 = 这条双曲线的格，其余（t、s_seed、kind=cells、mode、NMS）同 geofit，验证集选。
(c) 框缩放：网络输出的框绕中心按 k 缩放（infer_bandbox 的 K_GRID），验证集选 k——"框普遍偏小，扩大就涨"的上限对照。
(d) 官方框评估：GT 换成 gt_boxes_official.json（数据集 2 = 原数据集的框，数据集 1 = Roboflow 旋转框的外接框），
    各方法用在 HBAT 框验证集上选好的参数（fit / geofit 不重新选），阈值在官方框验证集上选。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geo19 as g  # noqa: E402
import report19 as r  # noqa: E402
import evaluate as ev  # noqa: E402
import infer_bandbox as ib  # noqa: E402
from aggregate_cv import paired  # noqa: E402

v2 = r.v2
RUNS = g.RUNS
SET3 = r.SETTINGS[:3]       # (title, ds, pre, cat, seeds)
ARMS = ["fpg_band", "fpg_boxmask"]
PROX_GRID = list(itertools.product((0.3, 0.5, 0.7), (0.1, 0.3), (8.0, 16.0, 32.0), ("union", "replace"), (None, 0.5, 0.7)))
_GT = {}


def gtf(ds, f, phase, official=False):
    k = (ds, f, official)
    if k not in _GT:
        _GT[k] = json.load(open(g.DATA / f"{ds}_f{f}_s100_hbatbox" / ("gt_boxes_official.json" if official else "gt_boxes.json"), encoding="utf-8"))
    return _GT[k][phase]


def load(ds, pre, arm, f, s, phase):
    c = RUNS / "cache" / f"{pre}ba_{arm}" / g.tag(f, s)
    dets = json.load(open(c / f"dets_{phase}.json")); metas = json.load(open(c / f"meta_{phase}.json"))
    attn = np.load(c / f"attn_{phase}.npz"); geo = np.load(c / f"geo_{phase}.npz")
    A56 = {}
    for stem in dets:
        A = attn[stem].astype(np.float32)
        A56[stem] = cv2.resize(A, (56, 56), interpolation=cv2.INTER_AREA) if A.shape != (56, 56) else A
    G = {stem: geo[stem].astype(np.float32) for stem in dets}
    return dets, metas, A56, G


def apply_members(dets, metas, memo, s_seed, kind, mode, nt, key):
    preds = {}
    for stem, dd in dets.items():
        sx, sy = metas[stem]["scale"]
        new = []
        for i, d in enumerate(dd):
            m = memo.get(key(stem, i)) if d[4] >= s_seed else None
            if m is None:
                new.append(list(d)); continue
            bx = g.member_box(m, kind)
            x1, y1, x2, y2 = d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy
            nb = bx if mode == "replace" else (min(x1, bx[0]), min(y1, bx[1]), max(x2, bx[2]), max(y2, bx[3]))
            nb = (max(0.0, nb[0]), max(0.0, nb[1]), min(224.0, nb[2]), min(224.0, nb[3]))
            new.append([nb[0] / sx, nb[1] / sy, nb[2] / sx, nb[3] / sy, float(d[4])])
        preds[stem] = g.nms(new, nt)
    return preds


def prox_members(A56, box, t, e):
    on = A56 >= t
    ys, xs = np.nonzero(on)
    cx, cy = (xs + 0.5) * 4, (ys + 0.5) * 4
    sel = (cx >= box[0] - e) & (cx <= box[2] + e) & (cy >= box[1] - e) & (cy <= box[3] + e)
    if sel.sum() < 3:
        return None
    return ys[sel], xs[sel], 0.0, 0.0, 1.0


def collect2(preds, ds, f, phase, cat):
    gt = gtf(ds, f, phase)
    out = [ev.collect(preds, gt)]
    if cat == "pipe" and phase == "test":
        out.append(ev.collect(preds, {k: v for k, v in gt.items() if v.get("category") == "pipe"}))
    return out


def job_ab(job):
    """(a) 几何打乱 和 (b) 邻近分组：一个 run、一个 phase，全部参数组。"""
    kind_, ds, pre, cat, arm, f, s, phase = job
    dets, metas, A56, G = load(ds, pre, arm, f, s, phase)
    stems = sorted(dets)
    out = []
    if kind_ == "shuf":
        rng = np.random.default_rng(1000 * f + s)
        perm = {a: b for a, b in zip(stems, np.roll(np.array(stems), 1 + int(rng.integers(len(stems) - 1))) if len(stems) > 1 else stems)}
        Gs = {st: G[perm[st]] for st in stems}
        memo = {}
        for t, s_seed, rr, kind, mode, nt in g.GRID:
            for stem, dd in dets.items():
                sx, sy = metas[stem]["scale"]
                for i, d in enumerate(dd):
                    if d[4] >= s_seed and (t, rr, stem, i) not in memo:
                        memo[(t, rr, stem, i)] = g.members(A56[stem], Gs[stem], (d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy), t, rr)
        for t, s_seed, rr, kind, mode, nt in g.GRID:
            out.append(collect2(apply_members(dets, metas, memo, s_seed, kind, mode, nt, lambda st, i: (t, rr, st, i)), ds, f, phase, cat))
    else:
        memo = {}
        for t, s_seed, e, mode, nt in PROX_GRID:
            for stem, dd in dets.items():
                sx, sy = metas[stem]["scale"]
                for i, d in enumerate(dd):
                    if d[4] >= s_seed and (t, e, stem, i) not in memo:
                        memo[(t, e, stem, i)] = prox_members(A56[stem], (d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy), t, e)
        for t, s_seed, e, mode, nt in PROX_GRID:
            out.append(collect2(apply_members(dets, metas, memo, s_seed, "cells", mode, nt, lambda st, i: (t, e, st, i)), ds, f, phase, cat))
    return job, out


def select(res, kind_, ds, pre, cat, arm, seeds, n_cfg):
    """合并验证集（10 seeds 平均）选参，返回每个 seed 的测试 F1。"""
    per = {}
    for ci in range(n_cfg):
        rows = []
        for s in seeds:
            pool = lambda ph, j=0: [res[(kind_, ds, pre, cat, arm, f, s, ph)][ci][j] for f in range(5)]  # noqa: E731
            cc = lambda xs: (np.concatenate([x[0] for x in xs]), np.concatenate([x[1] for x in xs]), sum(x[2] for x in xs))  # noqa: E731
            conf, vf = ev.select_conf(*cc(pool("val")))
            ts = cc(pool("test", 1 if cat == "pipe" else 0))
            rows.append((vf, ev.prf_at(*ts, conf)["F1"]))
        per[ci] = rows
    best = max(per, key=lambda ci: np.mean([x[0] for x in per[ci]]))
    return np.array([x[1] for x in per[best]]), best


def scale_ctrl(ds, pre, cat, arm, seeds, official=False):
    """(c) 网络框按 k 缩放，合并验证集选 k。"""
    per = {}
    for k in ib.K_GRID:
        rows = []
        for s in seeds:
            sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
            for f in range(5):
                rd = RUNS / ds / f"{pre}ba_{arm}" / g.tag(f, s)
                gv, gt_ = gtf(ds, f, "val", official), gtf(ds, f, "test", official)
                pv = {a: ib.scale_dets(b, k, (gv[a]["height"], gv[a]["width"])) for a, b in json.load(open(rd / "preds_val.json")).items()}
                pt = {a: ib.scale_dets(b, k, (gt_[a]["height"], gt_[a]["width"])) for a, b in json.load(open(rd / "preds_test.json")).items()}
                a1, b1, n1 = ev.collect(pv, gv); sv.append(a1); tv.append(b1); nv += n1
                tsub = gt_ if cat is None else {x: y for x, y in gt_.items() if y.get("category") == cat}
                a1, b1, n1 = ev.collect(pt, tsub); st.append(a1); tt.append(b1); nt += n1
            conf, vf = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
            rows.append((vf, ev.prf_at(np.concatenate(st), np.concatenate(tt), nt, conf)["F1"]))
        per[k] = rows
    best = max(per, key=lambda k: np.mean([x[0] for x in per[k]]))
    return np.array([x[1] for x in per[best]]), best


def eval_official(ds, pre, cat, seeds, exp_dir, preds_fn=None):
    """官方框：exp_dir 下的 preds_*.json（或 preds_fn(f, s, phase) 给的检测），阈值在官方框验证集上选。"""
    out = []
    for s in seeds:
        sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
        for f in range(5):
            gv, gt_ = gtf(ds, f, "val", True), gtf(ds, f, "test", True)
            pv = preds_fn(f, s, "val") if preds_fn else json.load(open(RUNS / ds / exp_dir / g.tag(f, s) / "preds_val.json"))
            pt = preds_fn(f, s, "test") if preds_fn else json.load(open(RUNS / ds / exp_dir / g.tag(f, s) / "preds_test.json"))
            a1, b1, n1 = ev.collect(pv, gv); sv.append(a1); tv.append(b1); nv += n1
            tsub = gt_ if cat is None else {x: y for x, y in gt_.items() if y.get("category") == cat}
            a1, b1, n1 = ev.collect(pt, tsub); st.append(a1); tt.append(b1); nt += n1
        conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
        out.append(ev.prf_at(np.concatenate(st), np.concatenate(tt), nt, conf)["F1"])
    return np.array(out)


def geofit_preds(ds, pre, arm, cfg):
    t, s_seed, rr, kind, mode, nt = cfg
    def fn(f, s, phase):
        dets, metas, A56, G = load(ds, pre, arm, f, s, phase)
        memo = {}
        for stem, dd in dets.items():
            sx, sy = metas[stem]["scale"]
            for i, d in enumerate(dd):
                if d[4] >= s_seed:
                    memo[(stem, i)] = g.members(A56[stem], G[stem], (d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy), t, rr)
        return apply_members(dets, metas, memo, s_seed, kind, mode, nt, lambda st, i: (st, i))
    return fn


def pc(a, b):
    p = paired(a, b)
    return f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] {p['wins']}/{p['losses']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=30)
    a = ap.parse_args()
    jobs = [(k, ds, pre, cat, arm, f, s, ph) for k in ("shuf", "prox") for _, ds, pre, cat, seeds in SET3 for arm in ARMS
            for f in range(5) for s in seeds for ph in ("val", "test")]
    res = {}
    with Pool(a.jobs) as p:
        for job, out in p.imap_unordered(job_ab, jobs, chunksize=2):
            res[job] = out
    L = ["# 实验 19 第 1 轮：设计检查", "", "测试 F1，10 seeds 均值；Δ = 后者 − 前者，按 seed 配对 [95% CI] 胜/负。各对照的参数都在合并验证集上选。", ""]
    for title, ds, pre, cat, seeds in SET3:
        L += [f"## {title}", "", "| 来源 | 网络输出 | 框缩放（k） | Voronoi | 邻近分组 | 几何打乱 | 投票解码 | 投票 − 打乱 | 投票 − 邻近 | 投票 − 缩放 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            net = r.values(ds, pre, cat, seeds, f"{arm}:net")[0]
            geo = r.values(ds, pre, cat, seeds, f"{arm}:geo")[0]
            vor = np.array([v2.seed_metrics(ds, f"{pre}ba_{arm}_bandbox_nms", s, cat)["F1"] for s in seeds])
            sh, _ = select(res, "shuf", ds, pre, cat, arm, seeds, len(g.GRID))
            pr, _ = select(res, "prox", ds, pre, cat, arm, seeds, len(PROX_GRID))
            sc, k = scale_ctrl(ds, pre, cat, arm, seeds)
            L.append(f"| {arm} | {net.mean():.3f} | {sc.mean():.3f}（{k}） | {vor.mean():.3f} | {pr.mean():.3f} | {sh.mean():.3f} | {geo.mean():.3f} | {pc(sh, geo)} | {pc(pr, geo)} | {pc(sc, geo)} |")
        sc0, k0 = scale_ctrl(ds, pre, cat, "orig_none", seeds)
        net0 = r.values(ds, pre, cat, seeds, "orig_none:net")[0]
        L += ["", f"无注意力 baseline：网络输出 {net0.mean():.3f}，框缩放 {sc0.mean():.3f}（k = {k0}）。", ""]
        # (d) 官方框
        rows = [("无注意力 baseline", "orig_none", None), ("论文主方法 + fit", "orig_band_fitbox", None),
                ("fpg band 网络输出", "fpg_band", None), ("fpg band + fit", "fpg_band_fitbox", None),
                ("fpg band + 投票解码", None, "fpg_band"), ("fpg box-mask + fit", "fpg_boxmask_fitbox", None), ("fpg box-mask + 投票解码", None, "fpg_boxmask")]
        vals = {}
        for name, exp, garm in rows:
            if exp:
                vals[name] = eval_official(ds, pre, cat, seeds, f"{pre}ba_{exp}")
            else:
                cfg = json.load(open(RUNS / f"geofit_{ds}.json"))[f"ba_{garm}"]["config"]
                vals[name] = eval_official(ds, pre, cat, seeds, None, geofit_preds(ds, pre, garm, tuple(cfg)))
        L += ["官方框评估（参数沿用 HBAT 框验证集选的，阈值在官方框验证集上选）：", "", "| 方法 | 官方框 F1 | 对论文主方法 + fit |", "|---|---|---|"]
        for name, _, _ in rows:
            L.append(f"| {name} | {vals[name].mean():.3f} | {'' if name == '论文主方法 + fit' else pc(vals['论文主方法 + fit'], vals[name])} |")
        L.append(f"\n官方框上 band − box-mask（投票解码）：{pc(vals['fpg box-mask + 投票解码'], vals['fpg band + 投票解码'])}；（+ fit）：{pc(vals['fpg box-mask + fit'], vals['fpg band + fit'])}\n")
        print("\n".join(L[-20:]), flush=True)
    (HERE / "results" / "check_r1.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
