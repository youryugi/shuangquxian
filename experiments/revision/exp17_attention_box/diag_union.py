"""诊断（只用验证集）：后处理 fit 改了框的什么。对每个真值框取 IoU 最大的检测（分数 ≥ 0.3），统计 宽 / 高 的 预测÷真值、中心偏移、IoU。
python diag_union.py <ds> <prefix> <exp> [<exp> ...]"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a
ds, pre = sys.argv[1], sys.argv[2]
seeds = a.S0 if ds == "ds1" else a.S1
def iou(p, g):
    ix = max(0, min(p[2], g[2]) - max(p[0], g[0])); iy = max(0, min(p[3], g[3]) - max(p[1], g[1]))
    i = ix * iy; u = (p[2]-p[0])*(p[3]-p[1]) + (g[2]-g[0])*(g[3]-g[1]) - i
    return i / u if u > 0 else 0
for exp in sys.argv[3:]:
    base = a.R12 if exp.startswith("off_") and ds == "ds1" else a.R16
    rw, rh, dx, dy, io, grow = [], [], [], [], [], []
    for s in seeds:
        for f in range(5):
            g = a.v2.gt(ds, f)["val"]
            P = json.load(open(base / ds / (pre + exp) / f"f{f}_seed{s}" / "preds_val.json"))
            for stem, r in g.items():
                dets = [d for d in P.get(stem, []) if d[4] >= 0.3]
                for b in r["boxes"]:
                    if not dets: io.append(0.0); continue
                    d = max(dets, key=lambda d: iou(d, b)); v = iou(d, b); io.append(v)
                    if v > 0.1:
                        rw.append((d[2]-d[0]) / (b[2]-b[0])); rh.append((d[3]-d[1]) / (b[3]-b[1]))
                        dx.append(((d[0]+d[2]) - (b[0]+b[2])) / 2 / (b[2]-b[0])); dy.append(((d[1]+d[3]) - (b[1]+b[3])) / 2 / (b[3]-b[1]))
    io = np.array(io); q = lambda x: "%.2f / %.2f / %.2f" % tuple(np.percentile(x, [25, 50, 75]))
    print(f"{exp:28s} IoU≥0.5 {np.mean(io >= 0.5):.3f}  IoU 中位 {np.median(io):.3f} | 宽比 {q(rw)} | 高比 {q(rh)} | 中心偏移/宽 {q(dx)} | 中心偏移/高 {q(dy)} | 0.3≤IoU<0.5 {np.mean((io >= 0.3) & (io < 0.5)):.3f}")
