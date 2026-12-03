"""核对 fit_gpu.fit_images 与 CPU 版 fit_hyperbola.fit_image 逐位相同，并测速度。

    python check_fit_gpu.py --runs ~/split_v2_mirror/experiments/revision/exp16_version_a/runs \
        --sources c_ba_ctxbh_band d1_s224_ba_ctxbh_band --folds 0 1 --seeds 10 0 --cpu-images 40

对每个 (来源, fold, seed, phase, t)：
  - 有 CPU 拟合缓存（runs/cache/fit/<来源>/<t>/...json）的，拿 GPU 结果和缓存逐项比（JSON 往返后完全相等才算一致）；
  - 另外对前 --cpu-images 张图现场跑一遍 CPU 的 fit_image，确认缓存就是当前代码的结果，并比较两边耗时。
来源前缀 c_ = 数据集 2（slope 网格 ds2），d1_ / d1old_ = 数据集 1（ds1 网格）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import fit_gpu
import fit_hyperbola as fh
from refine_with_band import attn_to_band, input_hw

T_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
S_MIN = 0.1


def norm(x):
    return json.loads(json.dumps(x))


def load(runs, src, f, s, ph):
    cd = runs / "cache" / src / f"f{f}_seed{s}"
    if not (cd / f"attn_{ph}.npz").exists():
        return None
    dets = json.load(open(cd / f"dets_{ph}.json"))
    metas = json.load(open(cd / f"meta_{ph}.json"))
    z = np.load(cd / f"attn_{ph}.npz")
    attn = {k: z[k].astype(np.float32) for k in z.files}
    return dets, metas, attn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--phases", nargs="+", default=["val", "test"])
    ap.add_argument("--t", nargs="+", type=float, default=list(T_GRID))
    ap.add_argument("--cpu-images", type=int, default=30, help="每个组合现场跑 CPU 版的图数（0 = 不跑）")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    runs = Path(a.runs).expanduser()
    tot = {"det": 0, "diff_cache": 0, "cmp_cache": 0, "diff_cpu": 0, "cmp_cpu": 0,
           "t_gpu": 0.0, "t_cpu": 0.0, "n_gpu": 0, "n_cpu": 0}
    bad = []
    for src in a.sources:
        fh.configure_slopes("ds2" if src.startswith("c_") else "ds1")
        for f in a.folds:
            for s in a.seeds:
                for ph in a.phases:
                    c = load(runs, src, f, s, ph)
                    if c is None:
                        print(f"skip {src} f{f} seed{s} {ph}: 没有缓存")
                        continue
                    dets, metas, attn = c
                    stems = sorted(dets)
                    for t in a.t:
                        bands = {st: attn_to_band(attn[st], t, input_hw(metas[st])) for st in stems}
                        for st in stems:                       # 向量化的竖直边缘距离 = 原版
                            tot["ved"] = tot.get("ved", 0) + 1
                            if not np.array_equal(fit_gpu._vertical_edge_distance(bands[st]), fh.vertical_edge_distance(bands[st])):
                                bad.append(("vertical_edge_distance", src, f, s, ph, t, st))
                        jobs = [(dets[st], bands[st], metas[st]["scale"], S_MIN) for st in stems]
                        if a.device.startswith("cuda"):
                            torch.cuda.synchronize()
                        t0 = time.time()
                        g = fit_gpu.fit_images(jobs, a.device)
                        tot["t_gpu"] += time.time() - t0
                        g = {st: norm({str(i): v for i, v in out.items()}) for st, out in zip(stems, g)}
                        nd = sum(len(v) for v in g.values())
                        tot["det"] += nd; tot["n_gpu"] += nd
                        cp = runs / "cache" / "fit" / src / str(t) / f"f{f}_seed{s}_{ph}.json"
                        if cp.exists():
                            ref = json.load(open(cp))
                            for st in stems:
                                for i in set(ref.get(st, {})) | set(g[st]):
                                    tot["cmp_cache"] += 1
                                    if ref.get(st, {}).get(i, "MISSING") != g[st].get(i, "MISSING"):
                                        tot["diff_cache"] += 1
                                        bad.append(("cache", src, f, s, ph, t, st, i, ref.get(st, {}).get(i, "MISSING"), g[st].get(i, "MISSING")))
                        if a.cpu_images:
                            sub = stems[:a.cpu_images]
                            t0 = time.time()
                            cpu = {st: norm({str(i): v for i, v in fh.fit_image(dets[st], bands[st], metas[st]["scale"], S_MIN).items()}) for st in sub}
                            tot["t_cpu"] += time.time() - t0
                            tot["n_cpu"] += sum(len(v) for v in cpu.values())
                            for st in sub:
                                for i in set(cpu[st]) | set(g[st]):
                                    tot["cmp_cpu"] += 1
                                    if cpu[st].get(i, "MISSING") != g[st].get(i, "MISSING"):
                                        tot["diff_cpu"] += 1
                                        bad.append(("cpu", src, f, s, ph, t, st, i, cpu[st].get(i, "MISSING"), g[st].get(i, "MISSING")))
                    print(f"{src} f{f} seed{s} {ph}: 累计 检测 {tot['det']}，与缓存不一致 {tot['diff_cache']}/{tot['cmp_cache']}，"
                          f"与现场 CPU 不一致 {tot['diff_cpu']}/{tot['cmp_cpu']}", flush=True)
    print()
    print(f"GPU：{tot['n_gpu']} 个检测 {tot['t_gpu']:.1f} s（{1000 * tot['t_gpu'] / max(1, tot['n_gpu']):.3f} ms / 检测）")
    if tot["n_cpu"]:
        print(f"CPU（单进程）：{tot['n_cpu']} 个检测 {tot['t_cpu']:.1f} s（{1000 * tot['t_cpu'] / tot['n_cpu']:.3f} ms / 检测）")
    print(f"与缓存不一致：{tot['diff_cache']} / {tot['cmp_cache']}；与现场 CPU 不一致：{tot['diff_cpu']} / {tot['cmp_cpu']}")
    for b in bad[:10]:
        print("  ", b)
    print("ALL_MATCH" if not bad and (tot["cmp_cache"] or tot["cmp_cpu"]) else "MISMATCH_OR_NOTHING_COMPARED")


if __name__ == "__main__":
    main()
