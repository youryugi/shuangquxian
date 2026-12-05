"""实验 19 第 8 轮：fpb = 第 6 轮 fpl 的底座（FPN 112 区域头 + 深监督 + P4 几何头）+ 第 7 轮 bcr 的 band ↔ 框一一对应路由。

几何头（P4，56×56）输出 7 通道：
  0–4 与 fpg / fpl 相同：到所属双曲线**顶点**的偏移 / 32 px、log slope、切线——HBAT 监督，推理时给投票解码（geofit）用；
  5–6 到**自己那个框中心**的偏移 / 32 px——一一对应监督（同 bcr：HBAT 曲线 ↔ 由它推出的 GT 框；boxmask arm 用包含它的最小框）。
特征：R = 方向联结（只按预测切线，±4 格 × 8 方向，A56 ⊙ proj(P4)；A56 = 112 区域图 2×2 平均）；
      每个格按通道 5–6 的投票落点把 R 用高斯核（σ = 8 px）送到 28×28 检测格（同 bcr 的 route），[F_r, log1p(N)] → 零初始化 1×1 → 加到检测特征。
损失 = fpg 的全部（区域 + 深监督 + 几何 0–4）+ 0.5 · L1(框中心偏移)。
推理消融：route_override = "self"（没有路由）；dir_override = "uniform"；attn_override 同 ba_common。初始化时与 fpg 输出逐位相同（注入层零初始化）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import _geo19 as g
from methods import _geo19e as ge
from methods import _geo19g as gg

ARMS = g.ARMS
OPTS = dict(lam_ctr=0.5)


class FPBNet(g.GeoNet):
    FPN, GEO = True, True
    DIR, VOTE = True, False

    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)
        C = g.OPTS["C"]
        self.g19_ctr = nn.Conv2d(64, 2, 1)                       # 与几何头共享前两层：接在 g19_geo[1] 的输出上
        self.g19_proj = nn.Sequential(nn.Conv2d(C, ge.OPTS["C"], 1, bias=False), nn.BatchNorm2d(ge.OPTS["C"]), nn.ReLU(inplace=True))
        self.g19_inj = nn.Conv2d(ge.OPTS["C"] + 1, tb.BASE_CH * 8, 1)
        nn.init.zeros_(self.g19_inj.weight); nn.init.zeros_(self.g19_inj.bias)
        self.dir_override = self.vote_override = self.route_override = None

    link = ge.LinkNet.link
    route = gg.BCRNet.route

    def forward(self, x, band=None):
        _, x = self.down1(x)
        f2, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")  # noqa: E731
        c4 = self.g19_c4(F.max_pool2d(feat, 2))
        c5 = self.g19_c5(F.max_pool2d(c4, 2))
        L = self.g19_lat
        p32 = L[4](c5)
        p16 = L[3](c4) + up(p32)
        p8 = L[2](feat) + up(p16)
        p4 = L[1](f3) + up(p8)
        p2 = L[0](f2) + up(p4)
        s2, s4, s8, s16 = (m(p) for m, p in zip(self.g19_smooth, (p2, p4, p8, p16)))
        a_logit = self.g19_region(s2)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        h = self.g19_geo[1](self.g19_geo[0](s4))
        geo, ctr = self.g19_geo[2](h), self.g19_ctr(h)
        A56 = F.avg_pool2d(A, 2).float()
        R = self.link(self.g19_proj(s4).float(), A56, geo)
        Rt = self.route(R, A56, ctr)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, A.shape[-1] // feat.shape[-1])], dim=1)) + self.g19_inj(Rt.to(feat.dtype))
        if self.training:
            self.aux["a_logit"], self.aux["geo"], self.aux["ctr"] = a_logit, geo, ctr
            self.aux["side"] = [hd(p) for hd, p in zip(self.g19_side, (s4, s8, s16))]
        else:
            self.last_geo = geo
        out_logit = None if self.training else a_logit
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), out_logit


def extra_loss(model, b, arm):
    total, info = g.extra_loss(model, b, arm)
    Gc, Vc = gg.batch_targets_bc(b, arm)
    v = Vc[:, 0]
    lc = ((model.aux["ctr"].float() - Gc[:, :2]).abs().sum(1) * v).sum() / v.sum().clamp(min=1.0)
    info["ctr_off"] = lc.detach()
    return total + OPTS["lam_ctr"] * lc, info


build = g.make_build(FPBNet)
