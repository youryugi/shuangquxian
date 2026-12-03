"""ema（实验 17 第 10 轮）：旁路版（ctxbh）+ 权重滑动平均（EMA），推理时用平均后的权重。

动机：band 图在训练集上 IoU 0.6–0.9、没见过的图上 0.35–0.40；实验 18 的门槛实验里验证 IoU 在第 60 轮之后下降——后半程在背训练集。
EMA 是最小的改动：结构、损失、训练过程都不变，只是推理用的权重 = 训练过程中权重的指数滑动平均（decay 0.998，约 500 步的窗口；
前期用 (1 + n) / (10 + n) 预热）。BatchNorm 的 running_mean / running_var 一起平均。
实现：平均值存成 buffer（ema__<参数名>，随 final.pth 保存）；extra_loss 里每步更新；model.eval() 时换成平均权重，model.train() 时换回。
注意：平均的是整个模型，检测头的输出也会变（不只是注意力图）。"""
from __future__ import annotations

import torch

import ba_common as bc
from methods.ctxbh import CtxBHNet

ARMS = ("band", "boxmask", "boxarc")
OPTS = dict(decay=0.998)


class EMANet(CtxBHNet):
    def init_ema(self):
        src = {k: v for k, v in self.state_dict(keep_vars=True).items() if v.dtype.is_floating_point}
        self._ema_src = src
        for k, v in src.items():
            self.register_buffer("ema__" + k.replace(".", "__"), v.detach().clone())
        self._ema_n, self._live = 0, None

    def _ema(self, k):
        return getattr(self, "ema__" + k.replace(".", "__"))

    @torch.no_grad()
    def ema_update(self):
        n = self._ema_n
        d = min(OPTS["decay"], (1 + n) / (10 + n))
        for k, v in self._ema_src.items():
            self._ema(k).mul_(d).add_(v.detach(), alpha=1 - d)
        self._ema_n = n + 1

    @torch.no_grad()
    def train(self, mode=True):
        super().train(mode)
        if not hasattr(self, "_ema_src"):
            return self
        if not mode and self._live is None:            # eval：换成平均权重
            self._live = {k: v.detach().clone() for k, v in self._ema_src.items()}
            for k, v in self._ema_src.items():
                v.copy_(self._ema(k))
        elif mode and self._live is not None:          # 回到训练：换回当前权重
            for k, v in self._ema_src.items():
                v.copy_(self._live[k])
            self._live = None
        return self

    def forward(self, x, band=None):
        return super().forward(x, band)


def extra_loss(model, b, arm):
    model.ema_update()
    return torch.zeros((), device=b.img.device), {}


def build(arm, seed):
    assert arm in ARMS, arm
    m = bc.paired(EMANet, seed, use_attn=True, extra_prefixes=("ctx_",), init_seed=seed)
    m.init_ema()
    return m
