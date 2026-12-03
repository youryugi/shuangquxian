"""adp（实验 17 第 10 轮）：旁路版（ctxbh）+ 注意力头输入的通道 dropout（Dropout2d，p = 0.2，只在训练时）。
动机同 ema：抑制注意力头背训练集。结构、初始化与 ctxbh 逐参数相同（没有新参数）；检测通路不经过 dropout。"""
from __future__ import annotations

import torch.nn.functional as F

import ba_common as bc
from methods.ctxbh import CtxBHNet

ARMS = ("band", "boxmask", "boxarc")
OPTS = dict(p=0.2)


class ADPNet(CtxBHNet):
    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(F.dropout2d(f3, OPTS["p"], self.training))
        return (*self._detect(feat), a_logit)


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(ADPNet, seed, use_attn=True, extra_prefixes=("ctx_",), init_seed=seed)
