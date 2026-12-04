"""实验 19 第 4 轮（阶段一：并集 vs 逐实例监督，ROI band 头）：导出、解码、汇总。在 v2 工作副本的 exp19_fpn_geometry/ 下运行（runs_r2）。

    python roi19.py export [--jobs 4]   # 每个 run：(1) 测试集用真值框当 ROI，量实例掩码质量；(2) val / test 的检测框当 ROI，存掩码定框的候选框
    python roi19.py decode [--jobs 16]  # 掩码定框参数网格，seed 10–12 合并验证集选参 → runs_r2/roifit_ds2.json
    python roi19.py report              # → results/r4.md

实例掩码质量（测试集，真值框当 ROI，预测阈值 0.5）：
  IoU_self = 预测与这个目标自己的 band（ROI 内）的 IoU；leak = 预测像素里落在别的目标 band 上（且不在自己 band 上）的比例。
掩码定框：检测（分数 ≥ s_seed）→ 外扩 1.2 的 ROI → M̂ ≥ t（t ∈ {0.3, 0.5, 0.7}）的格的外接框（映射回输入坐标，少于 3 格不动）→ 与检测框取并 / 替换 → NMS。
  3 × 2 × 2 × 3 = 36 组，验证集选。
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
ARMS = ["roiu_band", "roii_band"]
TS = (0.3, 0.5, 0.7)
GRID = list(itertools.product(range(len(TS)), (0.1, 0.3), ("union", "replace"), (None, 0.5, 0.7)))


def tag(f, s):
    return f"f{f}_seed{s}"


def export_one(job):
    import torch
    import ba_common  # noqa: F401
    import train_basic as tb
    from methods import _geo19 as g, _geo19c as gc, _geo19d as gd
    arm, f, s = job
    run, cache = RUNS / DS / f"{PRE}ba_{arm}" / tag(f, s), RUNS / "cache" / f"{PRE}ba_{arm}" / tag(f, s)
    if (cache / "roi_test.json").exists():
        return json.load(open(cache / "roi_quality.json"))
    data_dir = DATA / f"{DS}_f{f}_s100_hbatbox"
    M = importlib.import_module(f"methods.{arm.split('_')[0]}")
    model = M.build("band", s)
    model.load_state_dict(torch.load(run / "final.pth", map_location=tb.device))
    model.eval(); model.attn_override = None; model.aux = {}
    q = {"iou": [], "leak": []}
    for phase in ("val", "test"):
        dsx = tb.PreparedDataset(data_dir, phase, "masks_band")
        dets = json.load(open(cache / f"dets_{phase}.json")); metas = json.load(open(cache / f"meta_{phase}.json"))
        if phase == "test":      # 真值实例：用测试集的 HBAT 参数（gc.instances 读 g._gt_and_ann()，临时换成测试集）
            man = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
            g._STATE.clear()
            g._STATE["gt"] = json.load(open(data_dir / "gt_boxes.json", encoding="utf-8"))["test"]
            g._STATE["ann"] = json.load(open(man["hbat_json"], encoding="utf-8"))
        out = {}
        with torch.no_grad():
            for i in range(len(dsx)):
                img, *_, meta = dsx[i]
                stem = meta["stem"]
                sx, sy = metas[stem]["scale"]
                model(img.unsqueeze(0).to(tb.device))
                if phase == "test":
                    inst = gc.instances(stem, "band")
                    if inst:
                        bx = torch.tensor(np.stack([x[0] for x in inst]), device=tb.device).float()
                        Ms = torch.tensor(np.stack([x[1] for x in inst]), device=tb.device)
                        lg, eb = model.roi_masks(torch.zeros(len(bx), dtype=torch.long, device=tb.device), bx)
                        P = torch.sigmoid(lg) > 0.5
                        own = gd.roi_target(Ms, eb) > 0.5
                        uni = gd.roi_target((Ms.sum(0, keepdim=True) > 0).float().repeat(len(Ms), 1, 1), eb) > 0.5
                        for k in range(len(bx)):
                            p, o, u = P[k, 0], own[k, 0], uni[k, 0]
                            if o.sum() == 0:
                                continue
                            q["iou"].append(float((p & o).sum() / (p | o).sum()))
                            q["leak"].append(float((p & u & ~o).sum() / max(1, p.sum())))
                idx = [k for k, d in enumerate(dets[stem]) if d[4] >= 0.1]
                out[stem] = {}
                if not idx:
                    continue
                d = np.array([dets[stem][k] for k in idx], np.float32)
                bx = torch.tensor(d[:, :4] * [sx, sy, sx, sy], device=tb.device).float()
                lg, eb = model.roi_masks(torch.zeros(len(bx), dtype=torch.long, device=tb.device), bx)
                P = torch.sigmoid(lg)[:, 0].cpu().numpy(); eb = eb.cpu().numpy()
                n = P.shape[-1]
                for j, k in enumerate(idx):
                    res = []
                    for t in TS:
                        ys, xs = np.nonzero(P[j] >= t)
                        if len(ys) < 3:
                            res.append(None); continue
                        x1, y1, x2, y2 = eb[j]
                        cw, ch = (x2 - x1) / n, (y2 - y1) / n
                        res.append([float(max(0, x1 + xs.min() * cw)), float(max(0, y1 + ys.min() * ch)),
                                    float(min(224, x1 + (xs.max() + 1) * cw)), float(min(224, y1 + (ys.max() + 1) * ch))])
                    out[stem][str(k)] = res
        json.dump(out, open(cache / f"roi_{phase}.json", "w"))
    qq = {"iou": float(np.mean(q["iou"])), "leak": float(np.mean(q["leak"])), "n": len(q["iou"])}
    json.dump(qq, open(cache / "roi_quality.json", "w"))
    return qq


def cmd_export(a):
    jobs = [(arm, f, s) for arm in ARMS for f in range(5) for s in SEEDS]
    with Pool(a.jobs) as p:
        res = p.map(export_one, jobs)
    print(f"export done: {len(res)} runs", flush=True)


def decode_one(job):
    import evaluate as ev
    import geo19 as g19
    arm, f, s, phase = job
    c = RUNS / "cache" / f"{PRE}ba_{arm}" / tag(f, s)
    dets = json.load(open(c / f"dets_{phase}.json")); metas = json.load(open(c / f"meta_{phase}.json"))
    roi = json.load(open(c / f"roi_{phase}.json"))
    gt = json.load(open(DATA / f"{DS}_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))[phase]
    out = []
    for ti, s_seed, mode, nt in GRID:
        preds = {}
        for stem, dd in dets.items():
            sx, sy = metas[stem]["scale"]
            new = []
            for i, d in enumerate(dd):
                bx = roi.get(stem, {}).get(str(i), [None] * len(TS))[ti] if d[4] >= s_seed else None
                if bx is None:
                    new.append(list(d)); continue
                x1, y1, x2, y2 = d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy
                nb = bx if mode == "replace" else (min(x1, bx[0]), min(y1, bx[1]), max(x2, bx[2]), max(y2, bx[3]))
                new.append([nb[0] / sx, nb[1] / sy, nb[2] / sx, nb[3] / sy, float(d[4])])
            preds[stem] = g19.nms(new, nt)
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
        ti, s_seed, mode, nt = GRID[best]
        summary[arm] = dict(config=[TS[ti], s_seed, mode, nt], val=[x[0] for x in per[best]], test=[x[1] for x in per[best]],
                            ap50=[x[2] for x in per[best]], seeds=SEEDS)
        print(arm, summary[arm]["config"], f"val {np.mean(summary[arm]['val']):.3f} test {np.mean(summary[arm]['test']):.3f}", flush=True)
    json.dump(summary, open(RUNS / "roifit_ds2.json", "w"), indent=1)


def cmd_report(a):
    import report19 as r
    from aggregate_cv import paired
    r.v2.RUNS = RUNS
    roi = json.load(open(RUNS / "roifit_ds2.json"))
    vals = {}

    def get(k):
        if k not in vals:
            arm, kind = k.split(":")
            vals[k] = (np.array(roi[arm]["test"]), np.array(roi[arm]["ap50"])) if kind == "roi" else r.values(DS, PRE, None, SEEDS, k)
        return vals[k]

    def qual(arm):
        qs = {s: [json.load(open(RUNS / "cache" / f"{PRE}ba_{arm}" / tag(f, s) / "roi_quality.json")) for f in range(5)] for s in SEEDS}
        iou = np.array([np.average([q["iou"] for q in qs[s]], weights=[q["n"] for q in qs[s]]) for s in SEEDS])
        leak = np.array([np.average([q["leak"] for q in qs[s]], weights=[q["n"] for q in qs[s]]) for s in SEEDS])
        return iou, leak
    L = ["# 实验 19 第 4 轮（阶段一）：并集监督 vs 逐实例监督（ROI band 头；数据集 2，seed 10–12）", "",
         "两组网络、特征层、损失、训练完全相同（同 seed 逐参数相同的初始化），只换 ROI 头的目标：并集（ROI 里的 M_union）/ 实例（ROI 里的 M_i）。",
         "全图注意力头两组都照常用并集 band 监督；ROI 头不进入检测通路。测试 F1（5 折合并，3 seeds 均值），括号里 AP50。", "",
         f"掩码定框选中的参数：并集 {roi['roiu_band']['config']}，实例 {roi['roii_band']['config']}。", "",
         "| 方法 | ROI 掩码 IoU（自己的 band） | 漏到别的目标上的比例 | 网络输出 | + fit | + ROI 掩码定框 |", "|---|---|---|---|---|---|"]
    for name, arm in [("无注意力 baseline", "orig_none"), ("论文原方法", "orig_band")]:
        net = get(f"{arm}:net")
        fit = f"{get(f'{arm}:fit')[0].mean():.3f}" if arm != "orig_none" else ""
        L.append(f"| {name} | | | {net[0].mean():.3f} ({net[1].mean():.3f}) | {fit} | |")
    Q = {}
    for name, arm in [("ROI 头 + 并集监督（roiu）", "roiu_band"), ("ROI 头 + 实例监督（roii）", "roii_band")]:
        Q[arm] = qual(arm)
        net, fit, rf = get(f"{arm}:net"), get(f"{arm}:fit"), get(f"{arm}:roi")
        L.append(f"| {name} | {Q[arm][0].mean():.3f} | {Q[arm][1].mean():.3f} | {net[0].mean():.3f} ({net[1].mean():.3f}) | "
                 f"{fit[0].mean():.3f} ({fit[1].mean():.3f}) | {rf[0].mean():.3f} ({rf[1].mean():.3f}) |")
    pairs = [("网络输出", "roiu_band:net", "roii_band:net"), ("+ fit", "roiu_band:fit", "roii_band:fit"),
             ("+ ROI 掩码定框", "roiu_band:roi", "roii_band:roi"),
             ("网络输出：实例监督对论文原方法", "orig_band:net", "roii_band:net"),
             ("网络输出：实例监督对无注意力 baseline", "orig_none:net", "roii_band:net"),
             ("ROI 掩码定框（实例）对论文主方法 + fit", "orig_band:fit", "roii_band:roi")]
    L += ["", "| 比较（B − A） | A | B | Δ F1（胜/负） | 每个 seed 的 Δ | Δ AP50 |", "|---|---|---|---|---|---|"]
    for desc, a_, b_ in pairs:
        pa, pb = get(a_), get(b_)
        p, q = paired(pa[0], pb[0]), paired(pa[1], pb[1])
        L.append(f"| {desc} | {a_} {pa[0].mean():.3f} | {b_} {pb[0].mean():.3f} | {p['delta_mean']:+.3f}（{p['wins']}/{p['losses']}） | "
                 f"{', '.join(f'{x:+.3f}' for x in p['per_seed_delta'])} | {q['delta_mean']:+.3f} |")
    du, di = Q["roiu_band"], Q["roii_band"]
    L += ["", f"ROI 掩码（实例 − 并集）：IoU {(di[0] - du[0]).mean():+.3f}（每个 seed {', '.join(f'{x:+.3f}' for x in di[0] - du[0])}），"
          f"漏到别的目标上 {(di[1] - du[1]).mean():+.3f}（每个 seed {', '.join(f'{x:+.3f}' for x in di[1] - du[1])}）。"]
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "r4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "decode", "report"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    {"export": cmd_export, "decode": cmd_decode, "report": cmd_report}[a.cmd](a)
