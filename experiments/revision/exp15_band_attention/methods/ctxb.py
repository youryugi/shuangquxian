"""对照（实验 16 补充，"是不是任何大感受野的支路都行"）：bottleneck 上的通用上下文块，不经过注意力图。

bottleneck 特征（28×28×256）→ 1×1 卷积 256→32（GroupNorm, ReLU）→ 三层空洞残差 3×3（32 通道，空洞 2 / 4 / 8，GroupNorm，
与 MapReader 的 blocks 相同）→ 与 bottleneck 拼接后 1×1 融合（与 pbt_fuse 同结构）。感受野增加约 2 ×（2 + 4 + 8）× 8 = 224 px，
与读图器相当。没有注意力图、没有掩码监督（arm = none），不能做 fit。参数比 pbtr 少约 7 万（没有注意力头）。
初始化：主干和三个检测头与同 seed 的 baseline（off_none）逐参数相同，新模块在 seed + 20000 下建。"""
from __future__ import annotations

import torch
import torch.nn as nn

import ba_common as bc
import train_basic as tb
from methods.pbt import _conv_gn

ARMS = ("none",)


class CtxBNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=False, init_seed=0, **kw):
        assert not use_attn
        super().__init__(use_attn=False, fuse="gate", **kw)
        self._build_ctx(init_seed)

    def _build_ctx(self, init_seed):
        torch.manual_seed(init_seed + 20000)
        mid = tb.BASE_CH * 8
        self.ctx_stem = nn.Sequential(nn.Conv2d(mid, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.ReLU(inplace=True))
        self.ctx_blocks = nn.ModuleList([nn.Sequential(*_conv_gn(32, 32, 8, dil=d)) for d in (2, 4, 8)])
        self.ctx_fuse = nn.Sequential(nn.Conv2d(mid + 32, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.aux = {}

    def _detect(self, feat):
        r = self.ctx_stem(feat)
        for blk in self.ctx_blocks:
            r = r + blk(r)
        f = self.ctx_fuse(torch.cat([feat, r], dim=1))
        return self.heatmap_head(f), torch.sigmoid(self.wh_head(f)), self.offset_head(f)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        _, x = self.down3(x)
        feat = self.bottleneck(x)
        return (*self._detect(feat), None)


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(CtxBNet, seed, use_attn=False, extra_prefixes=("ctx_",), init_seed=seed)
