"""实验 18 第 2 轮：只给注意力监督用的辅助样本（图 + 掩码，没有检测标签）。

辅助样本只算注意力损失，所以不需要框、热图；检测 batch 的数据和顺序与不加辅助 batch 的 run 逐样本相同。

    variant = "ds1"   数据集 1 的 pipe 原图（新标注，145 个原图），只做水平翻转
    variant = "aug"   本折 ds2 训练图，先做信号编辑（抹除 / 减弱 / 粘贴别的训练图的回波），再做几何变换和增益抖动
    variant = "both"  每个样本一半概率取 "aug"、一半取 ds1 pipe（ds1 也做几何变换和增益抖动）
    kind    = "band" / "boxmask"   监督掩码 = band 多边形 / 填实的 HBAT 框。两者的图像操作完全相同，只换掩码。

信号编辑（只对 ds2，需要 HBAT 参数；公式同 exp5_signal_edit）：
    每个目标独立地：P_ERASE 抹掉（α = 0，它的掩码去掉）；P_WEAK 减弱（α ~ U(0.4, 0.9)，掩码保留）；其余不动。
        I' = L + g (I − L) + sqrt(1 − g²) σ n，g = Π_j (1 − m_j (1 − α_j))
    粘贴 0 / 1 / 2 个（概率 0.4 / 0.4 / 0.2）别的训练图的回波：echo = (I_src − L_src) · m_src 平移 (dx, dy) 后乘 α ~ U(0.5, 1) 加上去，
        掩码 = 平移后的 HBAT 目标重新画的 band（或它的框）。只用本折训练集的图和目标。
几何（图和掩码一起，边界镜像）：水平翻转 0.5；水平缩放 U(0.8, 1.25)（道间距变化，双曲线仍是双曲线）；
    竖直缩放 U(0.9, 1.1)；平移 ±20 px。
增益：对比度随深度线性变化 g(y)，两端 ~ U(0.75, 1.3)；整体亮度 ±0.05。

随机数：第 i 个辅助样本用 (seed, 18, i) 起独立的 Generator，不碰 random / torch 的随机数，结果与 worker 数无关。

    python aux_data.py preview --variant both --kind band     # 样张 → results/aux_preview_<variant>_<kind>.png
    python aux_data.py check                                    # 自己画的掩码和导出目录里的 PNG 是否一致
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "exp5_signal_edit"):
    sys.path.insert(0, str(REV / p))
import signal_edit as se  # noqa: E402
import train_basic as tb  # noqa: E402

hbat = se.hbat
IMG = 224
A = 56                       # 注意力图边长
P_ERASE, P_WEAK = 0.2, 0.3
WEAK_ALPHA = (0.4, 0.9)
PASTE_P = (0.4, 0.4, 0.2)    # 粘贴 0 / 1 / 2 个
PASTE_ALPHA = (0.5, 1.0)
PASTE_SHIFT = (90, 50)       # |dx|, |dy| 的上限（px）
THICK, TAIL = (1.0, 1.5), (0.5, 1.5)   # 编辑区域：厚度倍数、向下延伸（× 厚度），同 exp5 的训练设置
SX, SY, SHIFT = (0.8, 1.25), (0.9, 1.1), 20
GAIN, BRIGHT = (0.75, 1.3), 0.05


def box_of(o):
    hb = hbat.hyperbola_to_bbox(o, (IMG, IMG))
    return None if hb is None else (hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"])


def sup_mask(targets, kind):
    """监督掩码（224×224，0/1）。targets = [(HBAT 目标或 None, 框或 None)]：
    band = band 多边形的并（没有 band 参数的目标不画，同 masks_band）；boxmask = 框填实的并（同 masks_box）。"""
    m = np.zeros((IMG, IMG), np.float32)
    for o, b in targets:
        if kind == "band":
            if o is not None:
                m = np.maximum(m, (np.asarray(hbat.band_mask(o, (IMG, IMG))) > 127).astype(np.float32))
        elif b is not None:
            m[int(math.floor(b[1])):int(math.ceil(b[3])), int(math.floor(b[0])):int(math.ceil(b[2]))] = 1.0
    return m


def match_targets(boxes, objs):
    """每个 GT 框配上它的 HBAT 目标（band 推出的框与它 IoU > 0.9，贪心一对一，同 exp6 band_of_boxes）；
    有框没有 band 参数的目标记 (None, 框)：不编辑，band 掩码里没有它，框掩码里有。"""
    out, used = [[None, tuple(b)] for b in boxes], set()
    for o in objs:
        hb = box_of(o)
        best, bj = 0.0, -1
        for j, b in enumerate(boxes):
            if j not in used and hb is not None:
                v = tb.box_iou(hb, b)
                if v > best:
                    best, bj = v, j
        if best > 0.9:
            used.add(bj); out[bj][0] = o
        else:
            out.append([o, hb])
    return [tuple(t) for t in out]


def edit_region(o, thick, tail):
    return np.clip(gaussian_filter(se.target_mask(o, tail, thick), 1.0), 0, 1)


def shift2d(a, dx, dy):
    """整数平移，移出去的丢掉、空出来的补 0。"""
    out = np.zeros_like(a)
    h, w = a.shape
    xs, xd = (0, dx) if dx >= 0 else (-dx, 0)
    ys, yd = (0, dy) if dy >= 0 else (-dy, 0)
    ww, hh = w - abs(dx), h - abs(dy)
    if ww > 0 and hh > 0:
        out[yd:yd + hh, xd:xd + ww] = a[ys:ys + hh, xs:xs + ww]
    return out


def geo_gain(img, mask, rng):
    """几何变换 + 增益抖动。img、mask：224×224 float32。"""
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    sx = math.exp(rng.uniform(math.log(SX[0]), math.log(SX[1])))
    sy = rng.uniform(*SY)
    cx, cy = rng.uniform(0, IMG), rng.uniform(0, IMG)
    tx, ty = rng.uniform(-SHIFT, SHIFT), rng.uniform(-SHIFT, SHIFT)
    M = np.array([[sx, 0, (1 - sx) * cx + tx], [0, sy, (1 - sy) * cy + ty]], np.float32)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(np.ascontiguousarray(mask), M, (IMG, IMG), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mask = (mask > 0.5).astype(np.float32)
    g = np.linspace(rng.uniform(*GAIN), rng.uniform(*GAIN), IMG, dtype=np.float32)[:, None]
    mean = float(img.mean())
    img = np.clip(mean + (img - mean) * g + rng.uniform(-BRIGHT, BRIGHT), 0, 1).astype(np.float32)
    return img, mask


class AuxBand(Dataset):
    def __init__(self, variant, kind, ds2_dir, seed, n_samples, ds1_dir=None):
        assert variant in ("ds1", "aug", "both") and kind in ("band", "boxmask")
        self.variant, self.kind, self.seed, self.n = variant, kind, seed, n_samples
        self.ds2, self.ds1 = [], []
        if variant in ("aug", "both"):
            ds2_dir = Path(ds2_dir)
            man = json.load(open(ds2_dir / "manifest.json", encoding="utf-8"))
            ann = json.load(open(man["hbat_json"], encoding="utf-8"))
            gt = json.load(open(ds2_dir / "gt_boxes.json", encoding="utf-8"))["train"]
            files = {p.stem: p for p in (ds2_dir / "images" / "train").iterdir()}
            for stem in sorted(gt):
                g = gt[stem]
                assert (g["width"], g["height"]) == (IMG, IMG)
                objs = []
                for o in ann.get(g.get("band_key"), []) if g.get("band_key") else []:
                    o = hbat.normalize_obj(o)
                    if hbat.has_band(o):
                        objs.append(hbat.cap_span_to_bottom(o, (IMG, IMG)))
                I = np.asarray(Image.open(files[stem]).convert("L"), np.float64) / 255.0
                if objs:
                    big = np.clip(np.sum([se.target_mask(o, TAIL[1], THICK[1]) for o in objs], 0), 0, 1) > 0
                    excl = binary_dilation(big, iterations=3)
                else:
                    excl = np.zeros((IMG, IMG), bool)
                L = se.background(I, excl)
                self.ds2.append(dict(stem=stem, L=L, R=I - L, sigma=se.noise_sigma(I - L, excl), objs=objs,
                                     targets=match_targets(g["boxes"], objs)))
            self.sources = [(i, j) for i, d in enumerate(self.ds2) for j in range(len(d["objs"]))]
        if variant in ("ds1", "both"):
            ds1_dir = Path(ds1_dir)
            groups = {}
            for ph in ("train", "val", "test"):
                gt = json.load(open(ds1_dir / "gt_boxes.json", encoding="utf-8"))[ph]
                files = {p.stem: p for p in (ds1_dir / "images" / ph).iterdir()}
                mdir = ds1_dir / ("masks_band" if kind == "band" else "masks_box") / ph
                for stem in sorted(gt):
                    if gt[stem].get("category") == "pipe":
                        groups.setdefault(gt[stem].get("item", stem), []).append((files[stem], mdir / f"{stem}.png"))
            self.ds1 = [groups[k] for k in sorted(groups)]

    def __len__(self):
        return self.n

    def describe(self):
        return (f"variant={self.variant} kind={self.kind} | ds2 训练图 {len(self.ds2)} 张、可粘贴目标 "
                f"{len(getattr(self, 'sources', []))} 个 | ds1 pipe 原图 {len(self.ds1)} 个 | 共 {self.n} 个辅助样本")

    def sample_ds1(self, rng):
        copies = self.ds1[int(rng.integers(len(self.ds1)))]
        img_p, mask_p = copies[int(rng.integers(len(copies)))]
        img = np.asarray(Image.open(img_p).convert("L").resize((IMG, IMG), Image.BILINEAR), np.float32) / 255.0
        m = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
        if m.shape != (IMG, IMG):
            m = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST)
        return img, (m > 127).astype(np.float32)

    def sample_ds2(self, rng, log=None):
        d = self.ds2[int(rng.integers(len(self.ds2)))]
        thick, tail = rng.uniform(*THICK), rng.uniform(*TAIL)
        g = np.ones((IMG, IMG))
        keep = []
        for o, b in d["targets"]:
            if o is None:
                keep.append((o, b)); continue
            u = rng.random()
            if u < P_ERASE:
                a = 0.0
            elif u < P_ERASE + P_WEAK:
                a = rng.uniform(*WEAK_ALPHA); keep.append((o, b))
            else:
                keep.append((o, b)); continue
            g *= 1.0 - edit_region(o, thick, tail) * (1.0 - a)
            if log is not None:
                log.append(("erase" if a == 0 else f"weak {a:.2f}", b))
        out = d["L"] + g * d["R"] + np.sqrt(np.clip(1.0 - g ** 2, 0, None)) * rng.normal(0.0, d["sigma"], (IMG, IMG)) * (g < 1.0)
        for _ in range(int(rng.choice(3, p=PASTE_P))):
            si, sj = self.sources[int(rng.integers(len(self.sources)))]
            s = self.ds2[si]; o = s["objs"][sj]
            b0 = box_of(o)
            if b0 is None:
                continue
            for _try in range(5):
                dx = int(rng.integers(-PASTE_SHIFT[0], PASTE_SHIFT[0] + 1)); dy = int(rng.integers(-PASTE_SHIFT[1], PASTE_SHIFT[1] + 1))
                o2 = dict(o, x_vertex=o["x_vertex"] + dx, y_vertex=o["y_vertex"] + dy)
                b = box_of(o2)
                if b is not None and (b[2] - b[0]) >= 0.5 * (b0[2] - b0[0]) and (b[3] - b[1]) >= 0.5 * (b0[3] - b0[1]):
                    break
            else:
                continue
            a = rng.uniform(*PASTE_ALPHA)
            out = out + a * shift2d(s["R"] * edit_region(o, thick, tail), dx, dy)
            keep.append((o2, b))
            if log is not None:
                log.append((f"paste {a:.2f}", b))
        return np.clip(out, 0, 1).astype(np.float32), sup_mask(keep, self.kind)

    def make(self, i, log=None):
        rng = np.random.default_rng([self.seed, 18, i])
        if self.variant == "ds1":
            img, mask = self.sample_ds1(rng)
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            return np.ascontiguousarray(img), np.ascontiguousarray(mask)
        if self.variant == "both" and rng.random() < 0.5:
            img, mask = self.sample_ds1(rng)
        else:
            img, mask = self.sample_ds2(rng, log)
        return geo_gain(img, mask, rng)

    def __getitem__(self, i):
        img, mask = self.make(i)
        band = (cv2.resize(mask, (A, A), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)   # 同 train_basic：面积插值后按 0.5 二值化
        return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(band).unsqueeze(0)


DATASETS = REV / "shared" / "datasets"


def preview(variant, kind, n=24, fold=0):
    ds = AuxBand(variant, kind, DATASETS / f"ds2_f{fold}_s100_hbatbox", 0, n, DATASETS / "ds1_f0_s100_hbatbox")
    print(ds.describe())
    tiles = []
    for i in range(n):
        log = []
        img, mask = ds.make(i, log)
        _, band = ds[i]
        base = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        ov = base.copy()
        b = cv2.resize(band[0].numpy(), (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 0.5
        ov[b] = (0.55 * ov[b] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        cv2.putText(ov, ",".join(t for t, _ in log)[:34], (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
        tiles.append(np.concatenate([base, ov], axis=1))
    rows = [np.concatenate(tiles[r:r + 4], axis=1) for r in range(0, n, 4)]
    (HERE / "results").mkdir(exist_ok=True)
    out = HERE / "results" / f"aux_preview_{variant}_{kind}.png"
    cv2.imwrite(str(out), np.concatenate(rows, axis=0))
    print(out)


def check():
    """不做任何编辑时，自己画的 band / 框掩码应与导出目录里的 PNG 一致。"""
    for kind, sub in (("band", "masks_band"), ("boxmask", "masks_box")):
        bad = tot = 0
        for fold in range(5):
            d = DATASETS / f"ds2_f{fold}_s100_hbatbox"
            ds = AuxBand("aug", kind, d, 0, 1)
            for it in ds.ds2:
                png = cv2.imread(str(d / sub / "train" / f"{it['stem']}.png"), cv2.IMREAD_GRAYSCALE) > 127
                diff = int((png != (sup_mask(it["targets"], kind) > 0.5)).sum())
                bad += diff > 0; tot += 1
        print(f"{kind}: {tot} 张训练图里 {bad} 张与 {sub} 的 PNG 不一致")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["preview", "check"])
    ap.add_argument("--variant", default="both")
    ap.add_argument("--kind", default="band")
    a = ap.parse_args()
    preview(a.variant, a.kind) if a.stage == "preview" else check()
