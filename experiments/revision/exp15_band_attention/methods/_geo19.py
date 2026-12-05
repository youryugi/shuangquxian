"""实验 19 的公共部分：多尺度（FPN）Region Head + Geometry Head（methods/fpr.py、fpg.py、ogeo.py 共用）。

检测通路与论文原方法（orig）完全相同：bottleneck 特征拼上池化到 28×28 的区域图 → 1×1 融合 → 三个检测头；
主干、检测头、原注意力头、融合层的初始化与 orig 逐参数相同（paired），新模块在 seed + 20000 之后建。改动只在注意力分支：

  fpn=True   主干在 bottleneck（stride 8）之后再加两层下采样（stride 16 / 32，各一个 ConvBlock，128 通道），
             f2（stride 2）、f3（4）、bottleneck（8）、c4（16）、c5（32）各 1×1 侧连到 64 通道，自顶向下逐级上采样相加，各级 3×3 平滑：
               P2（112×112）→ Region Head（3×3 → 1×1）出区域图：高分辨率，保留两翼和边缘位置；
               P4 / P8 / P16 各一个 1×1 侧输出，深监督（目标 = band 面积占比的软图）：中、低分辨率学局部结构和整体形态；
               P4 → Geometry Head。
             区域图（112×112）经 consume() 后平均池化到 28×28 再融合；推理时缓存 112×112 的图给 fit。
  fpn=False  区域图就是原注意力头（f3 → 56×56），与 orig 相同；Geometry Head 接 f3。
  geo=True   Geometry Head（3×3 → 3×3 → 1×1，5 通道），在 56×56 上逐格预测：
               (dx, dy) = 本格到所属双曲线顶点的偏移 / 32 px，log slope，所属曲线在本格的单位切线（指向右）。
             只在被监督的格上算损失（band arm：band 格，归给中心线最近的那条曲线；boxmask arm：框格，归给包含它的最小的框，
             几何目标用框反推的伪曲线——与实验 0 的 boxpseudo 相同），L1（偏移、log slope）+ (1 − 余弦)（切线）。
             几何输出不进入检测通路（这一轮只看它作为监督对区域图和 fit 的作用；投票解码另外做）。

损失（开跑前定死，OPTS）：
  区域：0.7 ·（BCE + Dice）(区域图, 目标)；fpn 时目标 = 224 掩码面积插值到 112 后按 0.5 二值化，另加
        0.7 · 0.5 · 三级侧输出（BCE + Dice）的平均（目标 = 224 掩码面积插值到 56 / 28 / 14 的占比，不二值化）。
        fpn=False 时区域损失由 trainer 照常算（与 orig 相同）。
  几何：0.5 ·（|Δdx| + |Δdy| + |Δlog s| + (1 − cos)）在监督格上的平均。
目标在训练进程里按 stem 现算并缓存（掩码 PNG + HBAT 参数，--data 从命令行取）；水平翻转由"与 batch 里 56×56 掩码逐格相同的是哪一个"判断。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb

ARMS = ("band", "boxmask")
OPTS = dict(lam=0.7, side=0.5, lam_geo=0.5, off_scale=32.0, C=64)
MASK_DIR = {"band": "masks_band", "boxmask": "masks_box"}
_REPO = bc.REV.parent.parent
sys.path.insert(0, str(_REPO / "tools" / "annotation"))
import hbat  # noqa: E402


# ───────────────────────── 目标 ─────────────────────────
def _data_dir():
    return Path(sys.argv[sys.argv.index("--data") + 1])


_STATE = {}


def _gt_and_ann():
    if "gt" not in _STATE:
        d = _data_dir()
        _STATE["gt"] = json.load(open(d / "gt_boxes.json", encoding="utf-8"))["train"]
        man = json.load(open(d / "manifest.json", encoding="utf-8"))
        _STATE["ann"] = json.load(open(man["hbat_json"], encoding="utf-8"))
    return _STATE["gt"], _STATE["ann"]


def curve_y(dx, yv, s):
    a = max(1.0, abs(yv)); b = a / max(1e-3, s)
    return yv + a * (np.sqrt(1.0 + (dx / b) ** 2) - 1.0)


def curve_dydx(dx, yv, s):
    a = max(1.0, abs(yv)); b = a / max(1e-3, s)
    return a * (dx / b ** 2) / np.sqrt(1.0 + (dx / b) ** 2)


def box_to_curve(box, th=16.0):
    """实验 0 的 boxpseudo：顶点 = 框上边中点下 th/2，半宽 = 框宽 / 2，slope 由框高解出（输入坐标）。"""
    x1, y1, x2, y2 = box
    th = min(th, max(2.0, (y2 - y1) / 2.0))
    xv, yv, w = (x1 + x2) / 2.0, y1 + th / 2.0, max(1.0, (x2 - x1) / 2.0)
    y_edge = max(yv + 1.0, y2 - th / 2.0)
    a = max(1.0, abs(yv)); q = (y_edge - yv) / a + 1.0
    s = a * math.sqrt(max(q * q - 1.0, 1e-6)) / w
    return dict(xv=xv, yv=yv, s=float(np.clip(s, 0.5, 10.0)), w=w, th=th, tail=0.0)


def curves_input(stem, arm):
    """本图的曲线（输入坐标 224）：band = 有参数的 HBAT 对象；boxmask = 每个真值框的伪曲线。"""
    gt, ann = _gt_and_ann()
    g = gt[stem]
    sx, sy = bc.IMG / g["width"], bc.IMG / g["height"]
    out = []
    if arm == "band":
        for o in ann.get(g["band_key"], []) if g.get("band_key") else []:
            o = hbat.normalize_obj(o)
            if not hbat.has_band(o):
                continue
            out.append(dict(xv=o["x_vertex"] * sx, yv=o["y_vertex"] * sy, s=o["slope"] * sy / sx,
                            w=max(2.0, o["span"]) / 2.0 * sx, th=o["thickness"] * sy, tail=o["tail"] * sy))
    else:
        for x1, y1, x2, y2 in g["boxes"]:
            out.append(box_to_curve([x1 * sx, y1 * sy, x2 * sx, y2 * sy]))
    return out


def _resize_area(m, n):
    return cv2.resize(m.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)


def targets(stem, arm):
    """未翻转的目标：m56（与数据集做法相同，用来判断翻转）、t112（二值）、软目标 t56 / t28 / t14、geo (5, 56, 56)、valid (56, 56)。"""
    key = (stem, arm)
    if key in _STATE:
        return _STATE[key]
    m = cv2.imread(str(_data_dir() / MASK_DIR[arm] / "train" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    if m.shape != (bc.IMG, bc.IMG):
        m = cv2.resize(m, (bc.IMG, bc.IMG), interpolation=cv2.INTER_NEAREST)
    hard = (m > 127).astype(np.float32)
    m56 = _resize_area(hard, 56) > 0.5
    t = dict(m56=m56, t112=(_resize_area(hard, 112) > 0.5).astype(np.float32),
             soft=[_resize_area(hard, n) for n in (56, 28, 14)])
    geo = np.zeros((5, 56, 56), np.float32)
    valid = np.zeros((56, 56), bool)
    cs = curves_input(stem, arm)
    ys, xs = np.nonzero(m56)
    if cs and len(ys):
        cx, cy = (xs + 0.5) * 4.0, (ys + 0.5) * 4.0
        if arm == "band":
            # 每格归给中心线最近的曲线（在格中心的 x 上比较竖直距离；超出跨度的按到端点的距离）
            d = np.full((len(cs), len(ys)), np.inf)
            for k, c in enumerate(cs):
                xx = np.clip(cx, c["xv"] - c["w"], c["xv"] + c["w"])
                d[k] = np.hypot(cx - xx, cy - curve_y(xx - c["xv"], c["yv"], c["s"]))
            own = d.argmin(0)
            lim = np.array([cs[k]["th"] / 2 + cs[k]["tail"] + 6.0 for k in own])
            ok = d[own, np.arange(len(ys))] <= lim
        else:
            gtb = _gt_and_ann()[0][stem]
            sx, sy = bc.IMG / gtb["width"], bc.IMG / gtb["height"]
            bb = np.array(gtb["boxes"], float) * [sx, sy, sx, sy]
            area = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
            own = np.full(len(ys), -1)
            for k in np.argsort(-area):            # 小框后写
                inside = (cx >= bb[k, 0] - 2) & (cx <= bb[k, 2] + 2) & (cy >= bb[k, 1] - 2) & (cy <= bb[k, 3] + 2)
                own[inside] = k
            ok = own >= 0
            own = np.maximum(own, 0)
        for i in np.nonzero(ok)[0]:
            c = cs[own[i]]
            dxv = cx[i] - c["xv"]
            tg = np.array([1.0, curve_dydx(dxv, c["yv"], c["s"])]); tg /= np.linalg.norm(tg)
            geo[:, ys[i], xs[i]] = [(c["xv"] - cx[i]) / OPTS["off_scale"], (c["yv"] - cy[i]) / OPTS["off_scale"],
                                    math.log(max(c["s"], 1e-2)), tg[0], tg[1]]
            valid[ys[i], xs[i]] = True
    t.update(geo=geo, valid=valid)
    _STATE[key] = t
    return t


def flip_geo(geo):
    g = geo[:, :, ::-1].copy()
    g[0] *= -1.0          # dx
    g[4] *= -1.0          # 切线 y（切线始终指向右）
    return g


def flipped_by_boxes(b, i, meta):
    """掩码左右对称时用框判断翻转：batch 的目标反推的框中心 x 与真值框中心 x（输入坐标）比，取对得更近的方向。
    2026-12-03 修正：原来对称掩码一律当"没翻转"，box-mask arm 在数据集 1 上约 3–8% 的训练图因此在翻转时拿到没翻转的几何目标。"""
    bx = b.boxes()[i].float().cpu().numpy()
    sx, sy = meta["scale"]
    mb = np.array(meta["boxes"], float).reshape(-1, 4) * [sx, sy, sx, sy]
    if len(bx) == 0 or len(mb) == 0:
        return False
    cb = np.sort((bx[:, 0] + bx[:, 2]) / 2)
    cm = (mb[:, 0] + mb[:, 2]) / 2
    err = lambda c: float(np.mean([np.min(np.abs(np.sort(c) - x)) for x in cb]))  # noqa: E731
    return err(bc.IMG - cm) < err(cm)


def batch_targets(b, arm):
    hard = (b.band[:, 0] > 0.5).cpu().numpy()
    out = {"t112": [], "s56": [], "s28": [], "s14": [], "geo": [], "valid": []}
    for i, meta in enumerate(b.metas):
        t = targets(meta["stem"], arm)
        same, mirr = (hard[i] == t["m56"]).all(), (hard[i] == t["m56"][:, ::-1]).all()
        if same and mirr:
            fl = flipped_by_boxes(b, i, meta)      # 掩码对称：用框判断
        elif same:
            fl = False
        elif mirr:
            fl = True
        else:
            raise RuntimeError(f"目标与 batch 里的掩码对不上：{meta['stem']}")
        f = (lambda a: np.ascontiguousarray(a[..., ::-1])) if fl else (lambda a: a)
        out["t112"].append(f(t["t112"]))
        for k, s in zip(("s56", "s28", "s14"), t["soft"]):
            out[k].append(f(s))
        out["geo"].append(flip_geo(t["geo"]) if fl else t["geo"])
        out["valid"].append(f(t["valid"]))
    dev = b.band.device
    return {k: torch.from_numpy(np.stack(v).astype(np.float32)).to(dev).unsqueeze(1) if k != "geo"
            else torch.from_numpy(np.stack(v)).to(dev) for k, v in out.items()}


# ───────────────────────── 模型 ─────────────────────────
def _cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class GeoNet(tb.AttnBBoxNet):
    FPN, GEO = True, True

    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super().__init__(use_attn=True, fuse="concat", **kw)
        torch.manual_seed(init_seed + 20000)
        C = OPTS["C"]
        B = tb.BASE_CH
        if self.FPN:
            self.g19_c4 = tb.ConvBlock(B * 8, 128)
            self.g19_c5 = tb.ConvBlock(128, 128)
            self.g19_lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in (B * 2, B * 4, B * 8, 128, 128)])
            self.g19_smooth = nn.ModuleList([_cbr(C, C) for _ in range(4)])           # P2, P4, P8, P16
            self.g19_region = nn.Sequential(_cbr(C, 32), nn.Conv2d(32, 1, 1))
            self.g19_side = nn.ModuleList([nn.Conv2d(C, 1, 1) for _ in range(3)])
        if self.GEO:
            self.g19_geo = nn.Sequential(_cbr(C if self.FPN else B * 4, 64), _cbr(64, 64), nn.Conv2d(64, 5, 1))
        self.aux = {}

    def forward(self, x, band=None):
        _, x = self.down1(x)
        f2, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")  # noqa: E731
        side = None
        if self.FPN:
            c4 = self.g19_c4(F.max_pool2d(feat, 2))
            c5 = self.g19_c5(F.max_pool2d(c4, 2))
            L = self.g19_lat
            p32 = L[4](c5)
            p16 = L[3](c4) + up(p32)
            p8 = L[2](feat) + up(p16)
            p4 = L[1](f3) + up(p8)
            p2 = L[0](f2) + up(p4)
            s2, s4, s8, s16 = (m(p) for m, p in zip(self.g19_smooth, (p2, p4, p8, p16)))
            a_logit = self.g19_region(s2)                                         # 112×112
            side = [h(p) for h, p in zip(self.g19_side, (s4, s8, s16))]
            gfeat = s4
        else:
            a_logit = self.attn_head(f3)                                          # 56×56（与 orig 相同）
            gfeat = f3
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        gate = F.avg_pool2d(A, A.shape[-1] // feat.shape[-1])                      # 56 → 28（与 orig 相同）/ 112 → 28
        feat = self.fuse_conv(torch.cat([feat, gate], dim=1))
        if self.training:
            self.aux["a_logit"], self.aux["side"] = a_logit, side
            self.aux["geo"] = self.g19_geo(gfeat) if self.GEO else None
        else:
            self.last_geo = self.g19_geo(gfeat) if self.GEO else None
        out_logit = None if (self.training and self.FPN) else a_logit           # fpn：区域损失在 extra_loss 里算（尺寸不同）
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), out_logit


def geo_loss(pred, geo, valid):
    pred = pred.float()
    v = valid[:, 0]
    n = v.sum().clamp(min=1.0)
    l_off = ((pred[:, 0] - geo[:, 0]).abs() + (pred[:, 1] - geo[:, 1]).abs()) * v
    l_s = (pred[:, 2] - geo[:, 2]).abs() * v
    t = F.normalize(pred[:, 3:5], dim=1, eps=1e-6)
    l_t = (1.0 - (t * geo[:, 3:5]).sum(1)) * v
    return l_off.sum() / n, l_s.sum() / n, l_t.sum() / n


def extra_loss(model, b, arm):
    T = batch_targets(b, arm)
    total = torch.zeros((), device=b.band.device)
    info = {}
    if model.FPN:
        reg = tb.attn_loss_abs(model.aux["a_logit"].float(), T["t112"])
        side = sum(tb.attn_loss_abs(s.float(), T[k]) for s, k in zip(model.aux["side"], ("s56", "s28", "s14"))) / 3.0
        total = total + OPTS["lam"] * (reg + OPTS["side"] * side)
        info.update(att112=reg.detach(), att_side=side.detach())
    if model.GEO:
        lo, ls, lt = geo_loss(model.aux["geo"], T["geo"], T["valid"])
        total = total + OPTS["lam_geo"] * (lo + ls + lt)
        info.update(geo_off=lo.detach(), geo_slope=ls.detach(), geo_tan=lt.detach())
    return total, info


def make_build(cls):
    def build(arm, seed):
        assert arm in ARMS, arm
        return bc.paired(cls, seed, use_attn=True, extra_prefixes=("g19_",), init_seed=seed)
    return build
