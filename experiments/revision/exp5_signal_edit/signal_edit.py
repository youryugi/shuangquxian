"""实验 5：信号级编辑（signal-level editing）。用 HBAT band 把双曲线回波和背景分开，按 α 衰减回波（α = 0 即抹掉），
造出位置、形状、标签都精确的弱目标。框做不到：框里大半是层位和背景。

模型：I = L + S + N。L = 水平层位背景（每一行用 band 外的像素沿水平方向平滑、插值），S = 双曲线回波，N = 噪声 / 纹理。
编辑：I' = I + m · [ (α − 1)(I − L) + sqrt(1 − α²) · N_tex ]
  m     = 编辑区域（band 多边形，可向下延伸 tail_k × 厚度盖住振铃；σ = 1 px 羽化）
  N_tex = 同一行、band 外平移过来的真实纹理 I − L，补回被一起衰减掉的噪声，使噪声方差不变
α = 1 时 I' = I（逐像素相同）。

    python signal_edit.py samples [--tail-k 0 1]      # 样张：不同 α、不同 tail 的裁剪图 + 真实 weak 目标对照
    python signal_edit.py calib  [--tail-k 1]         # 对比度标定：编辑后的目标 vs 标注为 clear / medium / weak 的真实目标
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, gaussian_filter, median_filter

HERE = Path(__file__).resolve().parent
REV = HERE.parent
REPO = REV.parents[1]
sys.path.insert(0, str(REPO / "tools" / "annotation"))
import hbat  # noqa: E402

DS = REV / "shared" / "datasets"
IMG = 224


# ───────────────────────── 读数据 ─────────────────────────
_ann = None


def annotations():
    global _ann
    if _ann is None:
        man = json.load(open(DS / "ds2_f0_s100_hbatbox" / "manifest.json", encoding="utf-8"))
        _ann = json.load(open(man["hbat_json"], encoding="utf-8"))
    return _ann


def band_objects(gt_item):
    """一张图里有 band 参数的 HBAT 目标（与 exp0 CurveDataset 相同：normalize + cap_span_to_bottom）。"""
    out = []
    for o in annotations().get(gt_item.get("band_key"), []) if gt_item.get("band_key") else []:
        o = hbat.normalize_obj(o)
        if hbat.has_band(o):
            out.append(hbat.cap_span_to_bottom(o, (IMG, IMG)))
    return out


def test_items():
    """5 折测试集合并 = 全部 131 张图：[(fold, stem, image_path, gt_item)]。"""
    out = []
    for f in range(5):
        d = DS / f"ds2_f{f}_s100_hbatbox"
        gt = json.load(open(d / "gt_boxes.json", encoding="utf-8"))["test"]
        files = {p.stem: p for p in (d / "images" / "test").iterdir()}
        for stem in sorted(gt):
            out.append((f, stem, files[stem], gt[stem]))
    return out


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), np.float64) / 255.0


# ───────────────────────── 编辑 ─────────────────────────
def target_mask(o, tail_k=0.0, thickness_scale=1.0):
    """单个目标的编辑区域（0/1）：band 多边形，下沿再延伸 tail_k × 厚度。"""
    o = dict(o)
    o["tail"] = tail_k * o["thickness"]
    return np.asarray(hbat.band_mask(o, (IMG, IMG), thickness_scale=thickness_scale), np.float64) / 255.0


def background(I, excl, win=15):
    """每一行：band 外（excl = False）的像素按顺序排好做滑动中位数（窗口 win），再线性插值到整行 → L。
    被 band 盖住的段由两侧的稳健值线性连接（GPR 背景主要是水平层位）。整行都被盖住时沿用上一行。"""
    L = np.empty_like(I)
    prev = None
    for y in range(I.shape[0]):
        xs = np.flatnonzero(~excl[y])
        if len(xs) < 3:
            L[y] = prev if prev is not None else np.median(I[y])
            continue
        sm = median_filter(I[y, xs], size=min(win, len(xs)), mode="nearest")
        L[y] = np.interp(np.arange(I.shape[1]), xs, sm)
        prev = L[y]
    return L


def noise_sigma(N, excl):
    """band 外残差的稳健标准差（MAD），下限 1 个灰度级（JPEG 平坦区的 MAD 会是 0）。"""
    v = N[~excl]
    return max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 1.0 / 255.0)


def transplant(N, edit_support, excl, rng, sigma):
    """编辑区域里每一行的每个连续段，从同一行 band 外平移一段真实纹理过来；找不到完整的源段时不够的像素用高斯噪声补。"""
    T = np.zeros_like(N)
    H, W = N.shape
    for y in range(H):
        row = edit_support[y]
        if not row.any():
            continue
        idx = np.flatnonzero(row)
        segs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        for s in segs:
            a, b = s[0], s[-1]
            n = b - a + 1
            best, best_ok = None, -1
            for d in (n + 6, -(n + 6), 2 * n + 12, -(2 * n + 12), 48, -48, 96, -96):
                src = np.arange(a, b + 1) + d
                ok = (src >= 0) & (src < W)
                ok[ok] &= ~excl[y, src[ok]]
                if ok.sum() > best_ok:
                    best, best_ok = (d, ok), ok.sum()
                if ok.all():
                    break
            d, ok = best
            src = np.arange(a, b + 1) + d
            seg = rng.normal(0.0, sigma, n)
            seg[ok] = N[y, src[ok]]
            T[y, a:b + 1] = seg
    return T


def edit(I, objs, alpha, tail_k=1.0, thick=1.0, noise="gauss", seed=0, feather=1.0, return_parts=False):
    """把一张图里所有 band 目标的回波按 α 缩放（同一 α），噪声方差不变。α = 1 原样返回。
    thick：编辑区域厚度倍数（盖住顶点边缘）。
    noise = "gauss"：补 sqrt(1 − α²) × 稳健估计的白噪声（默认；本数据噪声很小，band 外的 I − L 大多是别处的结构）；
            "transplant"：从同一行 band 外平移真实的 I − L 过来。"""
    if alpha >= 1.0 or not objs:
        return (I.copy(), None) if return_parts else I.copy()
    masks = [target_mask(o, tail_k, thick) for o in objs]
    M = np.clip(np.sum(masks, 0), 0, 1)
    excl = binary_dilation(M > 0, iterations=3)
    L = background(I, excl)
    N = I - L
    sig = noise_sigma(N, excl)
    m = np.clip(gaussian_filter(M, feather), 0, 1) if feather > 0 else M
    support = m > 1e-3
    rng = np.random.default_rng(seed)
    T = transplant(N, support, excl, rng, sig) if noise == "transplant" else rng.normal(0.0, sig, I.shape) * support
    out = I + m * ((alpha - 1.0) * (I - L) + math.sqrt(max(0.0, 1.0 - alpha ** 2)) * T)
    out = np.clip(out, 0.0, 1.0)
    if return_parts:
        return out, dict(L=L, N=N, T=T, m=m, excl=excl, sigma=sig)
    return out


# ───────────────────────── 度量 ─────────────────────────
def contrast(I, objs, j):
    """目标 j 的可见度：band（只算第一弧，不含延伸）内 |I − L| 的均值 / 本图噪声 σ。L、σ 用排除所有目标后的背景估计。"""
    band = target_mask(objs[j], 0.0) > 0.5
    allm = np.clip(np.sum([target_mask(o, 1.0) for o in objs], 0), 0, 1) > 0
    excl = binary_dilation(allm, iterations=3)
    L = background(I, excl)
    N = I - L
    return float(np.mean(np.abs(I - L)[band]) / max(noise_sigma(N, excl), 1e-6))


# ───────────────────────── 样张 ─────────────────────────
def crop_box(o, margin=20):
    poly, _ = hbat.hyperbola_band_polygon(o)
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    x1, x2 = max(0, min(xs) - margin), min(IMG, max(xs) + margin)
    y1, y2 = max(0, min(ys) - margin), min(IMG, max(ys) + margin + o["thickness"])
    # 方形
    s = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, y1 = int(max(0, min(IMG - s, cx - s / 2))), int(max(0, min(IMG - s, cy - s / 2)))
    return x1, y1, int(x1 + s), int(y1 + s)


def to_tile(I, box, size=150, label=None):
    x1, y1, x2, y2 = box
    t = Image.fromarray((np.clip(I[y1:y2, x1:x2], 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC).convert("RGB")
    if label:
        d = ImageDraw.Draw(t)
        d.rectangle([0, 0, 8 * len(label) + 6, 14], fill=(0, 0, 0))
        d.text((3, 1), label, fill=(255, 255, 255))
    return t


def cmd_samples(args):
    items = test_items()
    rng = np.random.default_rng(0)
    pool = {"clear": [], "medium": [], "weak": []}
    for f, stem, path, g in items:
        objs = band_objects(g)
        for j, o in enumerate(objs):
            v = o.get("visibility")
            if v in pool and o["span"] >= 30:
                pool[v].append((stem, path, objs, j))
    pick = [pool["clear"][i] for i in rng.choice(len(pool["clear"]), 5, replace=False)] + \
           [pool["medium"][i] for i in rng.choice(len(pool["medium"]), 3, replace=False)]
    if args.stems:
        allp = [x for v in pool.values() for x in v]
        pick = [max([x for x in allp if x[0] == s], key=lambda x: x[2][x[3]]["span"]) for s in args.stems]
    alphas = [1.0, 0.6, 0.4, 0.25, 0.15, 0.0]
    size = 150
    for tk in args.tail_k:
        rows = []
        for stem, path, objs, j in pick:
            I = load_gray(path)
            box = crop_box(objs[j])
            rows.append([to_tile(edit(I, objs, a, tail_k=tk, thick=args.thick, noise=args.noise), box, size, f"{stem} a={a:g}") for a in alphas])
        sheet = Image.new("RGB", (size * len(alphas) + 4 * (len(alphas) - 1), size * len(rows) + 4 * (len(rows) - 1)), "white")
        for r, row in enumerate(rows):
            for c, t in enumerate(row):
                sheet.paste(t, (c * (size + 4), r * (size + 4)))
        out = HERE / "results" / f"samples_tail{tk:g}{args.tag}.png"
        sheet.save(out); print("wrote", out)
    # 真实 weak 目标对照
    wk = [pool["weak"][i] for i in rng.choice(len(pool["weak"]), min(12, len(pool["weak"])), replace=False)]
    tiles = [to_tile(load_gray(p), crop_box(objs[j]), size, f"{s} weak") for s, p, objs, j in wk]
    cols = 6
    sheet = Image.new("RGB", (cols * (size + 4) - 4, ((len(tiles) + cols - 1) // cols) * (size + 4) - 4), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * (size + 4), (i // cols) * (size + 4)))
    sheet.save(HERE / "results" / "real_weak.png"); print("wrote", HERE / "results" / "real_weak.png")


def empty_contrast(I, objs, j):
    """同形状的 band 平移到本图没有目标的地方（水平 ±50 / ±80 px，与所有目标的编辑区域不重叠）时的对比度 = 背景水平。"""
    allm = np.clip(np.sum([target_mask(o, 1.0, 1.25) for o in objs], 0), 0, 1) > 0
    for d in (50, -50, 80, -80, 110, -110):
        o = dict(objs[j]); o["x_vertex"] = o["x_vertex"] + d
        m = target_mask(o, 0.0) > 0.5
        if m.sum() > 50 and not (m & binary_dilation(allm, iterations=3)).any():
            excl = binary_dilation(allm | m, iterations=3)
            L = background(I, excl)
            return float(np.mean(np.abs(I - L)[m]) / max(noise_sigma(I - L, excl), 1e-6))
    return None


def cmd_calib(args):
    items = test_items()
    real = {"clear": [], "medium": [], "weak": []}
    edited, empty, resid0 = {}, [], []
    alphas = [1.0, 0.6, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.0]
    for f, stem, path, g in items:
        objs = band_objects(g)
        if not objs:
            continue
        I = load_gray(path)
        c1 = {}
        for j, o in enumerate(objs):
            c1[j] = contrast(I, objs, j)
            v = o.get("visibility")
            if v in real:
                real[v].append(c1[j])
            e = empty_contrast(I, objs, j)
            if e is not None:
                empty.append(e)
        for a in alphas:
            E = edit(I, objs, a, tail_k=args.tail_k, thick=args.thick, noise=args.noise)
            for j, o in enumerate(objs):
                c = contrast(E, objs, j)
                if o.get("visibility") in ("clear", "medium"):
                    edited.setdefault((o["visibility"], a), []).append(c)
                if a == 0.0:
                    resid0.append((stem, j, o.get("visibility"), c1[j], c))
    q = lambda v: f"{np.percentile(v, 25):.2f} / {np.median(v):.2f} / {np.percentile(v, 75):.2f}"
    emp_hi = float(np.percentile(empty, 90))
    lines = [f"# 对比度标定（tail_k = {args.tail_k}，厚度 × {args.thick}，噪声补偿 {args.noise}）", "",
             "对比度 = band 第一弧内 |I − L| 均值 / 本图噪声 σ（L、σ 排除所有目标后估计）。四分位：25% / 中位数 / 75%。", "",
             "| 参照 | n | 对比度 |", "|---|---|---|"]
    for v, x in real.items():
        lines.append(f"| 真实目标：{v} | {len(x)} | {q(x)} |")
    lines.append(f"| 背景水平：同形状 band 平移到空白处 | {len(empty)} | {q(empty)}（90% 分位 {emp_hi:.2f}） |")
    lines += ["", "| α | 编辑后的 clear | 编辑后的 medium |", "|---|---|---|"]
    for a in alphas:
        lines.append(f"| {a:g} | {q(edited[('clear', a)])} | {q(edited[('medium', a)])} |")
    bad = [r for r in resid0 if r[4] > emp_hi]
    lines += ["", f"α = 0 后对比度仍高于背景 90% 分位（{emp_hi:.2f}）的目标：{len(bad)} / {len(resid0)}（编辑不干净）", ""]
    lines += [f"- {s} #{j}（{v}）：原 {c:.2f} → α=0 {r:.2f}" for s, j, v, c, r in sorted(bad, key=lambda r: -r[4])]
    txt = "\n".join(lines)
    print(txt)
    (HERE / "results" / f"calib_tail{args.tail_k:g}_thick{args.thick:g}_{args.noise}.md").write_text(txt + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("samples"); s.add_argument("--tail-k", nargs="+", type=float, default=[0.0, 1.0])
    s.add_argument("--thick", type=float, default=1.0); s.add_argument("--noise", default="gauss")
    s.add_argument("--stems", nargs="*", default=None, help="只画这些图（每张图取跨度最大的目标）"); s.add_argument("--tag", default="")
    c = sub.add_parser("calib"); c.add_argument("--tail-k", type=float, default=1.0)
    c.add_argument("--thick", type=float, default=1.25); c.add_argument("--noise", default="gauss")
    args = ap.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    {"samples": cmd_samples, "calib": cmd_calib}[args.cmd](args)


if __name__ == "__main__":
    main()
