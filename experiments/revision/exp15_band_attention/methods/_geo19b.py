"""实验 19 第 2 轮：FPN 加进 224 层（f1，stride 1）+ 距离场 Geometry Head（methods/fpr224.py、fpd224.py 共用）。

与第 1 轮 fpr 的区别：
  - FPN 侧连多一层 f1（stride 1，224×224，32 通道），自顶向下一直到 P1；Region Head 接 P1，**在 224×224 上输出区域图**，
    目标 = 原始 224 掩码（不缩小、不重新二值化）；深监督仍是 P4 / P8 / P16 三级侧输出（目标 = band 面积占比）。
  - 区域图经 consume() 后平均池化 8 倍到 28×28 再与 bottleneck 拼接（检测通路与 orig 相同，初始化逐参数配对）。
  - DIST=True：Geometry Head（接 P1，3×3 → 3×3 → 1×1，sigmoid）预测**到双曲线中心线的距离场**：
        D(x, y) = min(dist((x, y), C), τ) / τ，τ = 32 px（截断，否则远处背景主导损失）；
    C = 本图全部双曲线的中心线（band arm：HBAT 参数；boxmask arm：框反推的伪曲线，与第 1 轮相同），在 224 上按 0.25 px 步长采样、落到像素；
    损失 L1，**全图**平均。距离场只作训练监督，不进入检测通路，推理时也不用。
损失：L = L_det + 0.7 ·（BCE + Dice）(224 区域图) + 0.7 · 0.5 · 三级侧输出平均 + 0.5 · L1(距离场)。
翻转判断与第 1 轮（修正后）相同：56×56 掩码不对称时看掩码，对称时看框中心。
"""
from __future__ import annotations

import cv2
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import _geo19 as g

ARMS = ("band", "boxmask")
OPTS = dict(lam=0.7, side=0.5, lam_dist=0.5, tau=32.0, C=64)


def targets2(stem, arm):
    key = ("r2", stem, arm)
    if key in g._STATE:
        return g._STATE[key]
    base = g.targets(stem, arm)
    m = cv2.imread(str(g._data_dir() / g.MASK_DIR[arm] / "train" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    if m.shape != (bc.IMG, bc.IMG):
        m = cv2.resize(m, (bc.IMG, bc.IMG), interpolation=cv2.INTER_NEAREST)
    free = np.ones((bc.IMG, bc.IMG), bool)          # True = 不在中心线上
    for c in g.curves_input(stem, arm):
        xs = np.arange(c["xv"] - c["w"], c["xv"] + c["w"] + 0.25, 0.25)
        ys = g.curve_y(xs - c["xv"], c["yv"], c["s"])
        px, py = np.floor(xs).astype(int), np.floor(ys).astype(int)
        ok = (px >= 0) & (px < bc.IMG) & (py >= 0) & (py < bc.IMG)
        free[py[ok], px[ok]] = False
    tau = OPTS["tau"]
    D = np.ones((bc.IMG, bc.IMG), np.float32) if free.all() else (np.minimum(ndi.distance_transform_edt(free), tau) / tau).astype(np.float32)
    t = dict(m56=base["m56"], t224=(m > 127).astype(np.float32), soft=base["soft"], dist=D)
    g._STATE[key] = t
    return t


def batch_targets2(b, arm):
    hard = (b.band[:, 0] > 0.5).cpu().numpy()
    out = {"t224": [], "s56": [], "s28": [], "s14": [], "dist": []}
    for i, meta in enumerate(b.metas):
        t = targets2(meta["stem"], arm)
        same, mirr = (hard[i] == t["m56"]).all(), (hard[i] == t["m56"][:, ::-1]).all()
        if same and mirr:
            fl = g.flipped_by_boxes(b, i, meta)
        elif same or mirr:
            fl = mirr and not same
        else:
            raise RuntimeError(f"目标与 batch 里的掩码对不上：{meta['stem']}")
        f = (lambda a: np.ascontiguousarray(a[..., ::-1])) if fl else (lambda a: a)
        out["t224"].append(f(t["t224"])); out["dist"].append(f(t["dist"]))
        for k, s in zip(("s56", "s28", "s14"), t["soft"]):
            out[k].append(f(s))
    dev = b.band.device
    return {k: torch.from_numpy(np.stack(v).astype(np.float32)).to(dev).unsqueeze(1) for k, v in out.items()}


def _cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class GeoNet2(tb.AttnBBoxNet):
    DIST = True

    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super().__init__(use_attn=True, fuse="concat", **kw)
        torch.manual_seed(init_seed + 20000)
        C, B = OPTS["C"], tb.BASE_CH
        self.g19_c4 = tb.ConvBlock(B * 8, 128)
        self.g19_c5 = tb.ConvBlock(128, 128)
        self.g19_lat = nn.ModuleList([nn.Conv2d(c, C, 1) for c in (B, B * 2, B * 4, B * 8, 128, 128)])   # f1 f2 f3 bottleneck c4 c5
        self.g19_smooth = nn.ModuleList([_cbr(C, C) for _ in range(4)])                                # P1 P4 P8 P16（P2 只作上采样中转）
        self.g19_region = nn.Sequential(_cbr(C, 32), nn.Conv2d(32, 1, 1))
        self.g19_side = nn.ModuleList([nn.Conv2d(C, 1, 1) for _ in range(3)])
        if self.DIST:
            self.g19_dist = nn.Sequential(_cbr(C, 32), _cbr(32, 32), nn.Conv2d(32, 1, 1))
        self.aux = {}

    def forward(self, x, band=None):
        f1, x = self.down1(x)
        f2, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")  # noqa: E731
        c4 = self.g19_c4(F.max_pool2d(feat, 2))
        c5 = self.g19_c5(F.max_pool2d(c4, 2))
        L = self.g19_lat
        p32 = L[5](c5)
        p16 = L[4](c4) + up(p32)
        p8 = L[3](feat) + up(p16)
        p4 = L[2](f3) + up(p8)
        p2 = L[1](f2) + up(p4)
        p1 = L[0](f1) + up(p2)
        s1, s4, s8, s16 = (m(p) for m, p in zip(self.g19_smooth, (p1, p4, p8, p16)))
        a_logit = self.g19_region(s1)                                                  # 224×224
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, A.shape[-1] // feat.shape[-1])], dim=1))
        if self.training:
            self.aux["a_logit"] = a_logit
            self.aux["side"] = [h(p) for h, p in zip(self.g19_side, (s4, s8, s16))]
            self.aux["dist"] = torch.sigmoid(self.g19_dist(s1)) if self.DIST else None
        out_logit = None if self.training else a_logit
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), out_logit


def extra_loss(model, b, arm):
    T = batch_targets2(b, arm)
    reg = tb.attn_loss_abs(model.aux["a_logit"].float(), T["t224"])
    side = sum(tb.attn_loss_abs(s.float(), T[k]) for s, k in zip(model.aux["side"], ("s56", "s28", "s14"))) / 3.0
    total = OPTS["lam"] * (reg + OPTS["side"] * side)
    info = dict(att224=reg.detach(), att_side=side.detach())
    if model.DIST:
        ld = (model.aux["dist"].float() - T["dist"]).abs().mean()
        total = total + OPTS["lam_dist"] * ld
        info["dist_l1"] = ld.detach()
    return total, info


def make_build(cls):
    def build(arm, seed):
        assert arm in ARMS, arm
        return bc.paired(cls, seed, use_attn=True, extra_prefixes=("g19_",), init_seed=seed)
    return build
