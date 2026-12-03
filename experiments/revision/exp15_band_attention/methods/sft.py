"""sft（实验 17 第 11 轮）：旁路版（ctxbh）+ 软目标——注意力头的监督从 0/1 的细掩码换成"到 band 边界的带符号距离"的软图。

现在的目标：224 的 band 掩码面积插值到 56×56 后按 0.5 二值化——band 只有 3–4 格厚，差一格就算全错，亚格的位置信息也丢了。
软目标（训练前固定）：sd = 像素到 band 边界的带符号距离（224 分辨率，band 内为负），T = 1 / (1 + exp(sd / τ))，τ = 3 px；
再面积平均到 56×56。0.5 等值线仍是 band 的边界（IoU、fit 的阈值含义不变），中心线约 0.9，边界外 7 px 约 0.1。
OPTS["tau"] = 0（sfa）：只做面积平均、不加坡度（= 去掉二值化，目标是每格被 band 覆盖的比例）。
损失形式不变：0.7 ·（BCE + Dice），目标换成 T（tb.attn_loss_abs 原样接受软目标）。网络、初始化与 ctxbh 逐参数相同。
实现：不改共享的数据集代码。训练时 forward 返回 a_logit = None（trainer 就不算原来的注意力损失），extra_loss 里按 stem 读训练集的掩码 PNG
（--data 从命令行取），自己算软目标；是否水平翻转由"与 batch 里的硬掩码逐格相同的是哪一个"判断（两个都不同就报错）。
arm：band / boxmask / boxarc（掩码目录随 arm）。"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import torch

import ba_common as bc
import train_basic as tb
from methods.ctxbh import CtxBHNet

ARMS = ("band", "boxmask", "boxarc")
OPTS = dict(tau=3.0, lam=0.7)
MASK_DIR = {"band": "masks_band", "boxmask": "masks_box", "boxarc": "masks_boxarc"}
_CACHE = {}


def _data_dir():
    return Path(sys.argv[sys.argv.index("--data") + 1])


def soft_target(stem, arm):
    """→ (硬掩码 56×56 bool，与数据集的做法相同；软目标 56×56 float32)，都是未翻转的。"""
    key = (stem, arm)
    if key not in _CACHE:
        m = cv2.imread(str(_data_dir() / MASK_DIR[arm] / "train" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if m.shape != (bc.IMG, bc.IMG):
            m = cv2.resize(m, (bc.IMG, bc.IMG), interpolation=cv2.INTER_NEAREST)
        hard = m > 127
        g = (bc.G_ATT, bc.G_ATT)
        hard56 = cv2.resize(hard.astype(np.float32), g, interpolation=cv2.INTER_AREA) > 0.5
        if OPTS["tau"] > 0 and hard.any():
            sd = ndi.distance_transform_edt(~hard) - ndi.distance_transform_edt(hard)
            t = 1.0 / (1.0 + np.exp(np.clip(sd / OPTS["tau"], -50, 50)))
        else:
            t = hard.astype(np.float64)
        _CACHE[key] = (hard56, cv2.resize(t.astype(np.float32), g, interpolation=cv2.INTER_AREA))
    return _CACHE[key]


class SFTNet(CtxBHNet):
    def forward(self, x, band=None):
        out = super().forward(x, band)
        if self.training:
            self.aux["a_logit"] = out[3]
            return (*out[:3], None)          # trainer 不再算原来的注意力损失
        return out


def extra_loss(model, b, arm):
    hard = (b.band[:, 0] > 0.5).cpu().numpy()
    ts = []
    for i, meta in enumerate(b.metas):
        h56, t56 = soft_target(meta["stem"], arm)
        if (hard[i] == h56).all():
            ts.append(t56)
        elif (hard[i] == h56[:, ::-1]).all():
            ts.append(np.ascontiguousarray(t56[:, ::-1]))
        else:
            raise RuntimeError(f"软目标与 batch 里的掩码对不上：{meta['stem']}")
    T = torch.from_numpy(np.stack(ts)).unsqueeze(1).to(b.band.device)
    loss = tb.attn_loss_abs(model.aux["a_logit"].float(), T)
    return OPTS["lam"] * loss, {"att_soft": loss.detach()}


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(SFTNet, seed, use_attn=True, extra_prefixes=("ctx_",), init_seed=seed)
