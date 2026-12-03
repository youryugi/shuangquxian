"""参照：论文原方法（band 监督的注意力头 + concat 融合），走插件接口。
band / boxmask / none 与实验 12 的 off_band / off_boxmask / off_none 逐位相同（复现检查用）；
unsup = 同一结构、注意力分支不监督（λ = 0）。注意力图经 consume()，可做推理消融。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb

ARMS = ("band", "boxmask", "unsup", "none", "boxarc")


class OrigNet(tb.AttnBBoxNet):
    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = None
        if self.use_attn:
            a_logit = self.attn_head(f3)
            A = bc.consume(self, torch.sigmoid(a_logit), band)
            feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1))
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def build(arm, seed):
    return bc.paired(OrigNet, seed, use_attn=arm != "none", fuse="concat")
