"""xfr（实验 17 第 5 轮）：读图器读"存好的预测图"（不是自己同时在训练的注意力头）。

诊断：注意力头在训练图上的预测比测试图上好很多（band IoU 0.56 对 0.37）。读图类方法都是在"训练图上的好图"上学怎么用图，
测试时图变差就用不上。这里把两步分开：先用交叉拟合给每张训练图生成"没见过这张图的模型"预测的图（exp17_attention_box/xfit17.py），
再训练一个读图器去读它（结构 = pbtr 的 MapReader + 融合，没有注意力头；初始化与 pbtr 的对应部分相同）。
arm：xfband / xfbox = 训练图用交叉拟合的图；insband / insbox = 训练图用样本内的图（对照：与以前的读图器同样的失配）。
四个 arm 的验证 / 测试图完全相同（都来自同 seed 的旁路版模型）。图是二值的（阈值 0.5）。"""
from __future__ import annotations

import torch
import torch.nn as nn

import ba_common as bc
import train_basic as tb
from methods.pbt import MapReader

ARMS = ("xfband", "insband", "xfbox", "insbox")


class XFRNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=False, init_seed=0, **kw):
        assert not use_attn
        super().__init__(use_attn=False, fuse="gate", **kw)
        torch.manual_seed(init_seed + 20000)
        self.pbt_reader = MapReader(32)
        self.pbt_fuse = nn.Sequential(nn.Conv2d(tb.BASE_CH * 8 + 32, tb.BASE_CH * 8, 1, bias=False),
                                      nn.BatchNorm2d(tb.BASE_CH * 8), nn.ReLU(inplace=True))
        self.oracle = True          # 导出预测时把存好的图传进 forward
        self.aux = {}

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        _, x = self.down3(x)
        feat = self.bottleneck(x)
        f = self.pbt_fuse(torch.cat([feat, self.pbt_reader(band[:, :1].to(feat.dtype))], dim=1))
        return self.heatmap_head(f), torch.sigmoid(self.wh_head(f)), self.offset_head(f), None


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(XFRNet, seed, use_attn=False, extra_prefixes=("pbt_",), init_seed=seed)
