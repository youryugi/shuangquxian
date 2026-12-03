"""对照（实验 16 补充，"把图喂给检测器对整个方法是否必要"）：上下文块 + band 旁路输出（不喂给检测头）+ fit。

检测通路与 ctxb 完全相同（bottleneck → 1×1 256→32 + 三层空洞残差 → 拼接 → 1×1 融合 → 三个检测头），初始化也与 ctxb 逐参数相同；
另加论文原来的注意力头（f3 → 3×3 128→64, BN, ReLU → 1×1 64→1），初始化与 off_band / pbtr 的注意力头逐参数相同，
按 arm 用 band / 填实的框 / 伪 band 监督（BCE + Dice，0.7，trainer 做），它的输出 **不进入检测通路**，只缓存下来给 fit 用。
推理消融（uniform / gt）应当与原输出完全相同——检测头不读这张图（自检）。"""
from __future__ import annotations

import torch

import ba_common as bc
from methods.ctxb import CtxBNet

ARMS = ("band", "boxmask", "boxarc")


class CtxBHNet(CtxBNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        # 跳过 CtxBNet.__init__ 的 assert：直接调用基类链，attn_head 在 ctx 模块之前建（与 pbtr 相同的随机数顺序）
        super(CtxBNet, self).__init__(use_attn=True, fuse="gate", **kw)
        self._build_ctx(init_seed)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)                 # 旁路输出：只用于注意力损失和 fit，不进入检测通路
        return (*self._detect(feat), a_logit)


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(CtxBHNet, seed, use_attn=True, extra_prefixes=("ctx_",), init_seed=seed)
