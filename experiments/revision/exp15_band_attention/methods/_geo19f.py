"""实验 19 第 6 轮：把前几轮有效的做法合在一起 + 方向引导的特征联结（methods/fpl.py）。

= 第 1 轮 fpg（FPN 112：f2 / f3 / bottleneck / c4 / c5 自顶向下，P2 出 112×112 区域图 + P4 / P8 / P16 深监督；几何头接 P4，
  逐格预测到顶点的偏移 / log slope / 切线，HBAT 监督；不用第 2 轮证明有害的 224 层）
+ 第 5 轮的特征联结（_geo19e.LinkNet.link）：在 P4（56×56，64 通道，融合了直到 stride 32 的上下文）上，
  H = A56 ⊙ proj(P4)（A56 = 112 区域图 2×2 平均），每格沿 8 个方向 ±4 格取邻居，权重 = A · 同实例亲和度（投票顶点距离，σ = 8 px）
  · 方向（预测切线，κ = 4）；结果池化到 28×28、经零初始化 1×1（64→256）加到融合后的检测特征上——初始时与 fpg 逐参数相同。
损失与 fpg 相同（区域 + 深监督 + 几何，_geo19.extra_loss）；推理时网络输出、fit、投票解码（geofit，第 1 轮）都可用。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
from methods import _geo19 as g
from methods import _geo19e as ge

ARMS = g.ARMS
OPTS = g.OPTS
extra_loss = g.extra_loss


class FPLNet(g.GeoNet):
    FPN, GEO = True, True
    DIR, VOTE = True, True

    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)
        C = g.OPTS["C"]
        self.g19_proj = nn.Sequential(nn.Conv2d(C, ge.OPTS["C"], 1, bias=False), nn.BatchNorm2d(ge.OPTS["C"]), nn.ReLU(inplace=True))
        self.g19_inj = nn.Conv2d(ge.OPTS["C"], self.fuse_conv[0].out_channels, 1)
        nn.init.zeros_(self.g19_inj.weight); nn.init.zeros_(self.g19_inj.bias)
        self.dir_override = self.vote_override = None

    link = ge.LinkNet.link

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
        geo = self.g19_geo(s4)
        G = self.link(self.g19_proj(s4).float(), F.avg_pool2d(A, 2).float(), geo)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, A.shape[-1] // feat.shape[-1])], dim=1)) \
            + self.g19_inj(F.avg_pool2d(G, 2).to(feat.dtype))
        if self.training:
            self.aux["a_logit"], self.aux["geo"] = a_logit, geo
            self.aux["side"] = [h(p) for h, p in zip(self.g19_side, (s4, s8, s16))]
        else:
            self.last_geo = geo
        out_logit = None if self.training else a_logit
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), out_logit


build = g.make_build(FPLNet)
