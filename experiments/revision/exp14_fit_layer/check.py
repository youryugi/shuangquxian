"""实验 14 开跑前的检查 2、3（README"开跑前的检查"）。不需要新模型：用本机已有的 v1 注意力图（basic_ds2/runs_cv/refine/hbatbox_aug_abs，
旧的 hbatbox_aug_abs 模型）和同一模型的检测（exp1_basic/runs_cv/ds2/hbatbox_aug_abs/preds_*.json）。

    python check.py hard    # 2. GPU 上的硬 fit 与 fit_hyperbola.fit_seed 逐个比较拟合结果
    python check.py soft    # 3. 二值输入时，软版本的得分 / 支持列数 / 左右范围 / 拟合框与硬版本相同；梯度有限
    python check.py same --a <run 目录> --b <run 目录>   # 1. 两个 run 的权重、预测、注意力缓存逐位相同（λ_fit = 0 对 c_off_band）
结果写到 results/check_<name>.md。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REV / "exp1_basic"))
import fit_hyperbola as fh  # noqa: E402
import fit_layer as fl  # noqa: E402
from refine_with_band import attn_to_band  # noqa: E402

ATTN = REV / "basic_ds2" / "runs_cv" / "refine" / "hbatbox_aug_abs"
PREDS = REV / "exp1_basic" / "runs_cv" / "ds2" / "hbatbox_aug_abs"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cases(seeds, phases=("val", "test"), ts=(0.5, 0.7), s_min=0.1):
    """每张图一个 case：(名字, bands [len(ts), 224, 224] bool（各阈值的 band 叠成一批）, 种子框列表)。"""
    for seed in seeds:
        for ph in phases:
            z = np.load(ATTN / f"f0_seed{seed}" / f"attn_{ph}.npz")
            preds = json.load(open(PREDS / f"f0_seed{seed}" / f"preds_{ph}.json"))
            for stem in sorted(z.files):
                boxes = [d[:4] for d in preds.get(stem, []) if d[4] >= s_min]
                bands = np.stack([attn_to_band(z[stem].astype(np.float32), t, (224, 224)) for t in ts])
                if boxes:
                    yield f"seed{seed}/{ph}/{stem}", bands, boxes


def check_hard(seeds):
    n = n_none_cpu = n_none_gpu = n_diff = 0
    worst, t_cpu, t_gpu, bad = 0.0, 0.0, 0.0, []
    keys = ("xv", "yv", "slope", "xl", "xr", "support", "n_cols", "thick", "y_top", "y_bot")
    for name, bands, boxes in cases(seeds):
        img = [i for i in range(len(bands)) for _ in boxes]
        allb = [tuple(b) for _ in range(len(bands)) for b in boxes]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        got = fl.fit_seeds_gpu(fl.maps_from_band(bands, DEV), img, allb)
        torch.cuda.synchronize(); t_gpu += time.perf_counter() - t0
        for i, box, b in zip(img, allb, got):
            if not bands[i].any():
                continue
            t0 = time.perf_counter(); a = fh.fit_seed(bands[i], box); t_cpu += time.perf_counter() - t0
            n += 1; n_none_cpu += a is None; n_none_gpu += b is None
            if (a is None) != (b is None):
                n_diff += 1; bad.append((name, i, box, "None 不一致", a is None, b is None)); continue
            if a is None:
                continue
            d = max(abs(float(a[k]) - float(b[k])) for k in keys)
            worst = max(worst, d)
            if d > 1e-4:
                n_diff += 1; bad.append((name, i, box, {k: (a[k], b[k]) for k in keys if abs(float(a[k]) - float(b[k])) > 1e-4}))
    L = ["# 检查 2：GPU 硬 fit 与 fit_hyperbola.fit_seed", "",
         f"数据：v1 的 hbatbox_aug_abs，fold 0，seed {seeds}，val + test，band 阈值 0.5 / 0.7（同一张图的两个阈值叠成一批），分数 ≥ 0.1 的检测作种子。", "",
         f"- 种子数 {n}；fit_seed 返回 None {n_none_cpu} 个，GPU 版 {n_none_gpu} 个",
         f"- 结果不一致（任一字段差 > 1e-4 或一边是 None）：**{n_diff} 个（{n_diff / max(n, 1):.2%}）**；一致的种子里最大字段差 {worst:.2e}",
         f"- 用时：fit_seed {1000 * t_cpu / max(n, 1):.1f} ms / 个，GPU 批量版 {1000 * t_gpu / max(n, 1):.1f} ms / 个（同时有两个训练进程在用这块卡）"]
    if bad:
        L += ["", "不一致的前 20 个：", ""] + [f"- {b}" for b in bad[:20]]
    return L


def check_soft(seeds):
    n = n_skip = 0
    dmax = {k: 0.0 for k in ("score", "n", "x1", "x2", "box")}
    n_mism, mass, bad = 0, [], []
    for name, bands, boxes in cases(seeds):
        P = torch.from_numpy(bands).to(DEV, torch.float32).requires_grad_(True)
        maps = fl.make_maps(P)
        hard_maps = fl.maps_from_band(bands, DEV)
        assert torch.equal(maps.G.detach(), hard_maps.G) and torch.equal(maps.D.detach(), hard_maps.D)
        for i in range(len(bands)):
            dv = np.minimum(fh.vertical_edge_distance(bands[i]), fh.DV_CAP)
            assert np.array_equal(maps.D[i].detach().cpu().numpy(), dv), "D 与 vertical_edge_distance 不同"
        img = [i for i in range(len(bands)) for _ in boxes]
        allb = [tuple(b) for _ in range(len(bands)) for b in boxes]
        r = fl.fit_soft(maps, img, allb)
        for j, (i, box) in enumerate(zip(img, allb)):
            n += 1
            ref = fh.fit_seed(bands[i], box) if bands[i].any() else None
            if not r["valid"][j]:
                n_skip += 1
                continue
            h = r["hard"][j]
            assert ref is not None and abs(ref["support"] - h["support"]) < 1e-4
            s0 = {k: float(v[j]) for k, v in r["soft0"].items()}
            diffs = {"score": abs(s0["score"] - h["support"]), "n": abs(s0["n"] - h["n_cols"]),
                     "x1": abs(s0["x1"] - h["xl"]), "x2": abs(s0["x2"] - (h["xr"] + 1)),
                     "box": float((r["box0"][j].cpu() - r["hard_box"][j]).abs().max())}
            for k, v in diffs.items():
                dmax[k] = max(dmax[k], v)
            if diffs["box"] > 1e-3 or diffs["score"] > 1e-3 or diffs["x1"] > 1e-3 or diffs["x2"] > 1e-3 or diffs["n"] > 1:
                n_mism += 1; bad.append((name, i, box, diffs))
            mass.append(float(r["top_mass"][j]))
        if r["valid"].any():
            # 反向：拟合框坐标之和对 P 求导，梯度有限；前向值 = 硬版本
            assert torch.allclose(r["box"][torch.as_tensor(r["valid"], device=DEV)].detach().cpu(), r["hard_box"][r["valid"]], atol=1e-3)
            g, = torch.autograd.grad(r["box"][torch.as_tensor(r["valid"], device=DEV)].sum(), P)
            assert torch.isfinite(g).all()
    L = ["# 检查 3：二值输入时软版本与硬版本相同", "",
         f"数据同检查 2（seed {seeds}）。P = 二值 band（requires_grad），G / D / 得分 / 范围都从 P 算。", "",
         "- G、D 与硬版本的 band 膨胀、vertical_edge_distance 封顶 12 逐像素相同（assert 通过）",
         f"- 种子数 {n}，其中不算拟合损失（硬版本不拟合，或拟合框太小）{n_skip} 个",
         f"- 选中曲线上，软与硬的最大差：得分 {dmax['score']:.2e}，支持列数 {dmax['n']:.0f}，x1 {dmax['x1']:.2e}，x2 {dmax['x2']:.2e}，"
         f"拟合框坐标 {dmax['box']:.2e} px",
         f"- 不一致（框 / 得分 / 范围差 > 1e-3，或列数差 > 1）：**{n_mism} 个**",
         f"- 得分最高的 {fl.TOPK} 条候选占全部 softmax 权重（τ = {fl.TAU}）的比例：中位数 {np.median(mass):.4f}，最小 {np.min(mass):.4f}",
         "- 层输出的拟合框前向值 = 硬版本拟合框；对 P 的梯度全部有限"]
    if bad:
        L += ["", "不一致的前 20 个：", ""] + [f"- {b}" for b in bad[:20]]
    return L


def check_same(a, b):
    a, b = Path(a), Path(b)
    sa = torch.load(a / "final.pth", map_location="cpu"); sb = torch.load(b / "final.pth", map_location="cpu")
    w_same = sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    p_same = all(json.load(open(a / f"preds_{ph}.json")) == json.load(open(b / f"preds_{ph}.json")) for ph in ("val", "test"))
    ca, cb = a.parent.parent.parent / "cache" / a.parent.name / a.name, b.parent.parent.parent / "cache" / b.parent.name / b.name
    c_same = True
    for ph in ("val", "test"):
        za, zb = np.load(ca / f"attn_{ph}.npz"), np.load(cb / f"attn_{ph}.npz")
        c_same &= sorted(za.files) == sorted(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)
        c_same &= json.load(open(ca / f"dets_{ph}.json")) == json.load(open(cb / f"dets_{ph}.json"))
    ok = w_same and p_same and c_same
    L = ["# 检查 1：λ_fit = 0 时与 c_off_band 逐位相同", "", f"- A = `{a}`", f"- B = `{b}`", "",
         f"- 权重（{len(sa)} 个张量）逐位相同：{w_same}", f"- 验证 / 测试预测相同：{p_same}", f"- 注意力图、检测缓存相同：{c_same}",
         "", f"**{'通过' if ok else '不通过'}**"]
    if not ok:
        print(chr(10).join(L)); sys.exit(1)
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["hard", "soft", "same"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--a"); ap.add_argument("--b")
    a = ap.parse_args()
    lines = check_same(a.a, a.b) if a.what == "same" else {"hard": check_hard, "soft": check_soft}[a.what](a.seeds)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"check_{a.what}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
