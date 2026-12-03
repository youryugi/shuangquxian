"""对照（实验 16 补充，"注意力图本身有没有用"）：读图器直接读特征，不经过 1 通道注意力图。

与 pbtr 的 unsup arm 只差一处：pbtr 是 f3 → [3×3 卷积 128→64, BN, ReLU] → [1×1 卷积 64→1] → sigmoid → 读图器（输入 1 通道）；
这里去掉 1×1 和 sigmoid，读图器的第一层直接读那 64 通道特征（3×3 卷积 64→16，其余与 MapReader 相同：
3×3 步长 2 卷积 16→32，三层空洞残差 2 / 4 / 8，GroupNorm），输出 28×28×32 与 bottleneck 拼接后 1×1 融合（与 pbt_fuse 同结构）。
没有注意力图、没有任何掩码监督（arm = none），不能做 fit。参数比 pbtr 多约 9k（第一层 64→16）。
初始化：主干和三个检测头与同 seed 的 baseline（off_none）逐参数相同，新模块在 seed + 20000 下建。"""
from __future__ import annotations

import torch
import torch.nn as nn

import ba_common as bc
import train_basic as tb
from methods.pbt import _conv_gn

ARMS = ("none",)


class FeatReader(nn.Module):
    """与 pbt.MapReader 相同，只是输入通道数 cin（MapReader 是 1）。"""

    def __init__(self, cin, ch=32, dils=(2, 4, 8)):
        super().__init__()
        self.stem = nn.Sequential(*_conv_gn(cin, 16, 4), *_conv_gn(16, ch, 8, stride=2))
        self.blocks = nn.ModuleList([nn.Sequential(*_conv_gn(ch, ch, 8, dil=d)) for d in dils])

    def forward(self, m):
        r = self.stem(m)
        for blk in self.blocks:
            r = r + blk(r)
        return r


class CtxFNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=False, init_seed=0, **kw):
        assert not use_attn
        super().__init__(use_attn=False, fuse="gate", **kw)
        torch.manual_seed(init_seed + 20000)
        # = 注意力头的第一层（tb.AttnBBoxNet.attn_head[0:3]）
        self.ctx_pre = nn.Sequential(nn.Conv2d(tb.BASE_CH * 4, tb.BASE_CH * 2, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(tb.BASE_CH * 2), nn.ReLU(inplace=True))
        self.ctx_reader = FeatReader(tb.BASE_CH * 2, 32)
        self.ctx_fuse = nn.Sequential(nn.Conv2d(tb.BASE_CH * 8 + 32, tb.BASE_CH * 8, 1, bias=False),
                                      nn.BatchNorm2d(tb.BASE_CH * 8), nn.ReLU(inplace=True))
        self.aux = {}

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        f = self.ctx_fuse(torch.cat([feat, self.ctx_reader(self.ctx_pre(f3))], dim=1))
        return self.heatmap_head(f), torch.sigmoid(self.wh_head(f)), self.offset_head(f), None


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(CtxFNet, seed, use_attn=False, extra_prefixes=("ctx_",), init_seed=seed)
