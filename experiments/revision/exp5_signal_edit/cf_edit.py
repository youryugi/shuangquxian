"""实验 5：counterfactual 训练的编辑器（挂在 exp1 train_basic.py 的训练集上，`--cf-edit band|box`）。

每个训练样本以 p_edit 的概率被编辑；被编辑时，每个有 band 参数的目标独立地：
  以 p_remove 的概率被抹掉（α = 0）：回波换成背景，它的框从标签里去掉 → 同一位置、同一上下文的负样本；
  否则 α ~ U(alpha_min, 1)：回波变弱，框保留 → 弱的正样本。
同一张图在不同 epoch 里时而原样、时而变弱、时而被抹掉，模型看到的是只差 band 内信号的成对样本：
要求它的判断跟着 band 里的信号走，而不是跟着上下文走。

mode = "band"：编辑区域 = band 多边形；每个样本随机取厚度 × U(1, 1.5)、向下延伸 U(0.5, 1.5) × 厚度
               （benchmark 固定用 1.25 / 1.0，训练用随机参数，模型不能只认一种编辑痕迹）。
mode = "box" ：编辑区域 = 整个 GT 框（对照：框标注能做的同一件事，框内背景跟着一起被改）。
编辑公式与 signal_edit.edit 相同，多个目标的增益相乘：g = Π_j (1 − m_j (1 − α_j))，
  I' = L + g (I − L) + sqrt(1 − g²) σ n。L 在初始化时按"最大编辑区域"排除后逐行插值一次算好。

随机数：每个样本用 (seed, stem, 该 stem 被取的次数) 起一个独立的 Generator，不碰 random / torch 的随机数，
所以数据顺序和翻转与不编辑的 baseline 逐样本相同（--workers 1 时可复现）。
"""
from __future__ import annotations

import math
import zlib

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

import signal_edit as se

IMG = se.IMG


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def _box_mask(b):
    m = np.zeros((IMG, IMG), np.float64)
    m[int(math.floor(max(b[1], 0))):int(math.ceil(min(b[3], IMG))), int(math.floor(max(b[0], 0))):int(math.ceil(min(b[2], IMG)))] = 1.0
    return m


class Editor:
    def __init__(self, ds, mode="band", p_edit=0.5, p_remove=0.3, alpha_min=0.3, seed=0,
                 thick_range=(1.0, 1.5), tail_range=(0.5, 1.5), feather=1.0):
        assert mode in ("band", "box")
        self.mode, self.p_edit, self.p_remove, self.alpha_min, self.seed = mode, p_edit, p_remove, alpha_min, seed
        self.thick_range, self.tail_range, self.feather = thick_range, tail_range, feather
        self.data = {}      # stem -> dict(I, L, R, sigma, targets=[(obj, box_index)])
        self.calls = {}
        n_t = n_img = 0
        hbat = se.hbat
        for stem in ds.stems:
            g = ds.gt[stem]
            objs = se.band_objects(g)
            boxes = g["boxes"]
            targets, used = [], set()
            for o in objs:
                hb = hbat.hyperbola_to_bbox(o, (IMG, IMG))
                if hb is None:
                    continue
                hb = [hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"]]   # 与 prepare_data.hbat_boxes 相同
                best, bj = 0.0, -1
                for j, b in enumerate(boxes):
                    if j not in used:
                        v = _iou(hb, b)
                        if v > best:
                            best, bj = v, j
                if best > 0.9:
                    used.add(bj); targets.append((o, bj))
            if not targets:
                continue
            I = np.asarray(Image.open(ds.files[stem]).convert("L"), np.float64) / 255.0
            if self.mode == "band":
                big = [se.target_mask(o, tail_range[1], thick_range[1]) for o, _ in targets]
            else:
                big = [_box_mask(boxes[j]) for _, j in targets]
            excl = binary_dilation(np.clip(np.sum(big, 0), 0, 1) > 0, iterations=3)
            L = se.background(I, excl)
            self.data[stem] = dict(I=I, L=L, R=I - L, sigma=se.noise_sigma(I - L, excl), targets=targets)
            n_t += len(targets); n_img += 1
        self.n_targets, self.n_images = n_t, n_img

    def describe(self):
        return (f"mode={self.mode} p_edit={self.p_edit} p_remove={self.p_remove} alpha~U({self.alpha_min},1) "
                f"thick×U{self.thick_range} tail×U{self.tail_range} | 可编辑目标 {self.n_targets} 个 / {self.n_images} 张图")

    def apply(self, stem, img, boxes):
        d = self.data.get(stem)
        if d is None:
            return img, boxes
        k = self.calls.get(stem, 0); self.calls[stem] = k + 1
        rng = np.random.default_rng([self.seed, zlib.crc32(stem.encode()), k])
        if rng.random() >= self.p_edit:
            return img, boxes
        if self.mode == "band":
            thick = rng.uniform(*self.thick_range); tail = rng.uniform(*self.tail_range)
        g = np.ones((IMG, IMG))
        drop = set()
        for o, j in d["targets"]:
            if rng.random() < self.p_remove:
                a = 0.0; drop.add(j)
            else:
                a = rng.uniform(self.alpha_min, 1.0)
            m = se.target_mask(o, tail, thick) if self.mode == "band" else _box_mask(boxes[j])
            if self.feather > 0:
                m = np.clip(gaussian_filter(m, self.feather), 0, 1)
            g *= 1.0 - m * (1.0 - a)
        noise = rng.normal(0.0, d["sigma"], (IMG, IMG)) * (g < 1.0)
        out = d["L"] + g * d["R"] + np.sqrt(np.clip(1.0 - g ** 2, 0, None)) * noise
        out = Image.fromarray(np.round(np.clip(out, 0, 1) * 255).astype(np.uint8), "L")
        return out, [b for j, b in enumerate(boxes) if j not in drop]
