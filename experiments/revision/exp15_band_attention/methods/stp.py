"""stp（实验 17 第 8 轮）：旁路版（ctxbh）+ 注意力头里的条带池化（借鉴 Strip Pooling, Hou et al., CVPR 2020）。

细长结构的上下文沿一个方向很长、另一个方向很窄。在原注意力头的 3×3 卷积之后加一个条带池化模块：
    h = 沿行平均（→ H×1）后 3×1 卷积，w = 沿列平均（→ 1×W）后 1×3 卷积，展开相加 → ReLU → 1×1 卷积（零初始化）→ 残差加回特征。
零初始化 → 初始化时输出与 ctxbh 逐位相同；注意力头原有的层与 ctxbh / off_band 同初始化，新模块在 seed + 40000 下建。
损失不变（0.7 ·（BCE + Dice））。OPTS["cl"] = True（stc）时再加 cld 的 clDice 项。图不进检测通路。"""
from __future__ import annotations

import torch
import torch.nn as nn

import ba_common as bc
from methods import cld
from methods.ctxbh import CtxBHNet

ARMS = ("band", "boxmask", "boxarc")
OPTS = dict(cl=False)


class STPNet(CtxBHNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)
        torch.manual_seed(init_seed + 40000)
        c = self.attn_head[0].out_channels
        self.stp_h = nn.Sequential(nn.Conv2d(c, c, (3, 1), padding=(1, 0), bias=False), nn.GroupNorm(8, c))
        self.stp_w = nn.Sequential(nn.Conv2d(c, c, (1, 3), padding=(0, 1), bias=False), nn.GroupNorm(8, c))
        self.stp_out = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.stp_out.weight); nn.init.zeros_(self.stp_out.bias)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        z = self.attn_head[:-1](f3)                                   # 3×3 卷积 + BN + ReLU（原样）
        s = self.stp_h(z.mean(3, keepdim=True)) + self.stp_w(z.mean(2, keepdim=True))    # (B, c, H, 1) + (B, c, 1, W) 广播
        z = z + self.stp_out(torch.relu(s))
        a_logit = self.attn_head[-1](z)
        if self.training:
            self.aux["a_logit"] = a_logit
        return (*self._detect(feat), a_logit)


def extra_loss(model, b, arm):
    if not OPTS["cl"]:
        return torch.zeros((), device=b.img.device), {}
    return cld.extra_loss(model, b, arm)


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(STPNet, seed, use_attn=True, extra_prefixes=("ctx_", "stp_"), init_seed=seed)
