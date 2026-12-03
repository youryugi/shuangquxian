"""参照：实验 9 / 12 的"band 当 Non-local 权重"（bias：Non-local 的 logit 加 log(A + 0.02)），走插件接口。
band / boxmask 与实验 12 的 bias_band / bias_boxmask 同一网络、同一初始化（nl.build）；unsup = 同一结构、注意力分支不监督。
注意力图经 consume()：推理消融时融合和 Non-local 的偏置一起换。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import ba_common as bc
import train_nl as nl

ARMS = ("band", "boxmask", "unsup")


class NLBNet(nl.GuidedNet):
    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        gate = F.avg_pool2d(A, 2)
        feat = self.fuse_conv(torch.cat([feat, gate], dim=1))
        feat, self.last_attn = self.nl(feat, torch.log(gate + nl.EPS))
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def build(arm, seed):
    model = nl.build("bias", "band" if arm == "unsup" else arm, seed)
    model.__class__ = NLBNet
    return model
