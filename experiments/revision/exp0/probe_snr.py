"""SNR 压力测试的手工版：候选（curve_local 的框和曲线）固定，只给原图加高斯噪声，
看区域特征（框内能量）和沿曲线特征（沿弧能量、沿弧覆盖率）区分 TP / FP 的 AUC 随噪声怎么变。
匹配滤波的预测：噪声越大，沿曲线特征相对区域特征的优势越大。

    python probe_snr.py [--seeds 0 1 2] [--sigmas 0 0.05 0.1 0.2 0.3]
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

import probe_separability as ps

HERE = Path(__file__).resolve().parent
NAMES = ["box_mean", "box_contrast", "curve_on", "curve_cov", "curve_stack", "curve_semb"]


def set_noise(sigma):
    """之后 ps.candidates 读到的图都加同一份高斯噪声（每张图固定种子）；能量图和带符号图用同一份带噪图。"""
    ps._ecache.clear(); ps._rcache.clear()

    def load_gray(path):
        im = np.asarray(Image.open(path).convert("L"), np.float32) / 255.0
        if sigma > 0:
            rng = np.random.default_rng(zlib.crc32(Path(path).name.encode()))
            im = im + rng.normal(0, sigma, im.shape).astype(np.float32)
        return im
    ps.load_gray = load_gray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="curve_local")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0, 0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--min-score", type=float, default=0.05, help="只看分数不太低的候选（排除大量明显的空候选）")
    args = ap.parse_args()
    DS = ps.REV / "shared" / "datasets"
    gt = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}
    dst = {f: ps.tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "test") for f in range(5)}
    im0 = np.asarray(Image.open(next(iter(dst[0].files.values()))).convert("L"), np.float32) / 255.0
    rows = []
    for sg in args.sigmas:
        set_noise(sg)
        auc = {n: [] for n in NAMES}
        for s in args.seeds:
            T = []
            for f in range(5):
                T += ps.candidates(HERE / "runs" / "ds2" / args.exp / f"f{f}_seed{s}", dst[f], "test", gt[f]["test"])
            T = [c for c in T if c["s1"] >= args.min_score]
            y = [c["tp"] for c in T]
            for n in NAMES:
                auc[n].append(roc_auc_score(y, [c[n] for c in T]))
        rows.append((sg, {n: (np.mean(v), np.min(v), np.max(v)) for n, v in auc.items()}))
        print(sg, {n: round(v[0], 3) for n, v in rows[-1][1].items()}, flush=True)
    lines = [f"# SNR 压力测试（手工特征）：{args.exp} 候选固定，图上加噪声（seeds {args.seeds}，候选分数 ≥ {args.min_score}）", "",
             f"原图灰度 [0, 1]，行去中位数后的标准差约 {float(np.std(im0 - np.median(im0, axis=1, keepdims=True))):.3f}（一张图示例）。"
             "AUC = 该特征单独区分 TP / FP（stage 1 排序下 IoU ≥ 0.5 匹配）。", "",
             "| 噪声 σ | " + " | ".join(NAMES) + " | curve_on − box_mean | curve_semb − box_mean |", "|" + "---|" * (len(NAMES) + 3)]
    for sg, a in rows:
        lines.append(f"| {sg} | " + " | ".join(f"{a[n][0]:.3f}" for n in NAMES) +
                     f" | {a['curve_on'][0] - a['box_mean'][0]:+.3f} | {a['curve_semb'][0] - a['box_mean'][0]:+.3f} |")
    txt = "\n".join(lines)
    print(txt)
    (HERE / "results" / f"r2_probe_snr_{args.exp}.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
