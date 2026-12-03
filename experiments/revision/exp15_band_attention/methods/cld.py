"""cld（实验 17 第 8 轮）：旁路版（ctxbh）+ clDice 连通性损失（借鉴细长结构分割：Shit et al., clDice, CVPR 2021）。

现在的注意力损失 BCE + Dice 不关心连通性：band 的翼部断一小段，像素损失很小，但后处理 fit 的连通块会因此丢掉整段尾巴。
clDice 用软骨架衡量"预测的骨架落在真值里的比例（Tprec）"和"真值的骨架被预测盖住的比例（Tsens）"：
    clDice = 1 − 2 · Tprec · Tsens / (Tprec + Tsens)
软骨架 = 反复做软腐蚀 / 软开运算（min / max 池化，iter 次；56×56 上 band 约 3–4 格厚，iter = 3）。按 batch 合并统计（与原来的 Dice 相同）。
总的注意力损失 = 0.7 ·（BCE + Dice）（trainer，原样）+ lam_cl · clDice（extra_loss）。网络结构、初始化与 ctxbh 逐参数相同；图不进检测通路。
arm：band / boxmask / boxarc 都加同一项（目标换成本 arm 的掩码）。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import ba_common as bc
from methods.ctxbh import CtxBHNet

ARMS = ("band", "boxmask", "boxarc")
OPTS = dict(lam_cl=0.7, iters=3)


def soft_erode(x):
    return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)), -F.max_pool2d(-x, (1, 3), 1, (0, 1)))


def soft_open(x):
    return F.max_pool2d(soft_erode(x), 3, 1, 1)


def soft_skel(x, iters):
    skel = F.relu(x - soft_open(x))
    for _ in range(iters):
        x = soft_erode(x)
        delta = F.relu(x - soft_open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def cldice(p, y, iters):
    """p、y (B, 1, H, W) ∈ [0, 1]。返回 clDice 损失、Tprec、Tsens。"""
    sp, sy = soft_skel(p, iters), soft_skel(y, iters)
    tprec = ((sp * y).sum() + 1.0) / (sp.sum() + 1.0)
    tsens = ((sy * p).sum() + 1.0) / (sy.sum() + 1.0)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens), tprec, tsens


class CLDNet(CtxBHNet):
    def forward(self, x, band=None):
        out = super().forward(x, band)
        if self.training:
            self.aux["a_logit"] = out[3]
        return out


def extra_loss(model, b, arm):
    p = torch.sigmoid(model.aux["a_logit"].float())
    loss, tprec, tsens = cldice(p, b.band[:, :1].float(), OPTS["iters"])
    return OPTS["lam_cl"] * loss, {"cldice": loss.detach(), "tsens": tsens.detach()}


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(CLDNet, seed, use_attn=True, extra_prefixes=("ctx_",), init_seed=seed)
