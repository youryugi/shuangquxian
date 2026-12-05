"""实验 19 第 4 轮（阶段一）：并集监督 vs 逐实例监督，只换监督、不换网络（methods/roiu.py、roii.py）。

两组网络完全相同（同一 seed 逐参数相同）：
  - 检测通路 = 论文原方法 orig（f3 → 注意力头 → 56×56 全图 band 图，concat 融合进 bottleneck），全图注意力头照常用并集 band 监督（0.7 ·（BCE + Dice），trainer 算）；
  - 另加一个 ROI band 头：每个目标框（中心不变、宽高 × 1.2，带一点上下文）用 ROIAlign 从 f3（stride 4，128 通道）和 bottleneck（stride 8，256 通道）
    各取 14×14 → 拼成 384 通道 → 4 个 3×3 卷积（128）→ 上采样 2 倍 → 3×3 卷积（64）→ 1×1，出这个目标的 28×28 band 掩码 M̂_i。
唯一的区别是 M̂_i 的目标：
  roiu：ROI 里的并集 band（M_union = ∪ M_j 在这个框里的部分）——"当前的监督方式"；
  roii：ROI 里这个目标自己的 band M_i（其他目标的 band 在这里算背景）。
ROI 头损失：0.7 · BCE（对全部实例平均）；目标 = 224 掩码在 ROI 里 56×56 点采样后 2×2 平均（每格的覆盖比例，软目标，两组相同）。
训练时 ROI = 有 band 参数的真值目标的框（hbat.hyperbola_to_bbox，与 GT 框相同）；推理时 ROI = 检测框（inst 导出另做）。
ROI 头不进入检测通路（阶段一只问"实例信息有没有价值"）。
ROIAlign 用可分离的双线性插值矩阵乘法实现（einsum），反向确定（torchvision.ops.roi_align 的反向不确定，训练开着确定性模式）。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import _geo19 as g
from methods import _geo19c as gc

ARMS = ("band",)
OPTS = dict(lam_roi=0.7, expand=1.2, S=14, OUT=28)


def interp_matrix(a, b, S, n, stride):
    """ROI 在一条轴上的采样：[a, b]（输入坐标，(K,)）上 S 个等距点 → 在长度 n、步长 stride 的特征轴上的双线性权重 (K, S, n)。"""
    s = (torch.arange(S, device=a.device, dtype=torch.float32) + 0.5) / S
    p = (a[:, None] + s[None] * (b - a)[:, None]) / stride - 0.5
    p = p.clamp(0, n - 1)
    i0 = p.floor().long()
    i1 = (i0 + 1).clamp(max=n - 1)
    w1 = (p - i0.float())
    return F.one_hot(i0, n).float() * (1 - w1)[..., None] + F.one_hot(i1, n).float() * w1[..., None]


def roi_crop(feat, img_idx, boxes, S, stride):
    """feat (B, C, H, W)，boxes (K, 4) 输入坐标，img_idx (K,) → (K, C, S, S)。"""
    H, W = feat.shape[-2:]
    Wy = interp_matrix(boxes[:, 1], boxes[:, 3], S, H, stride)
    Wx = interp_matrix(boxes[:, 0], boxes[:, 2], S, W, stride)
    return torch.einsum("ksh,kchw,ktw->kcst", Wy, feat[img_idx].float(), Wx)


def expand(boxes, k):
    cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
    w, h = (boxes[:, 2] - boxes[:, 0]) * k, (boxes[:, 3] - boxes[:, 1]) * k
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def _cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class RoiNet(tb.AttnBBoxNet):
    TARGET = "union"

    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super().__init__(use_attn=True, fuse="concat", **kw)
        torch.manual_seed(init_seed + 20000)
        B = tb.BASE_CH
        self.g19_roi = nn.Sequential(_cbr(B * 4 + B * 8, 128), _cbr(128, 128), _cbr(128, 128), _cbr(128, 128))
        self.g19_up = _cbr(128, 64)
        self.g19_out = nn.Conv2d(64, 1, 1)
        self.aux = {}

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        self.roi_src = (f3, feat)                       # ROI 头取 fusion 之前的特征
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1))
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit

    def roi_masks(self, img_idx, boxes):
        """boxes (K, 4) 输入坐标（未外扩）→ (K, 1, 28, 28) logits，以及外扩后的框。"""
        eb = expand(boxes, OPTS["expand"])
        f3, feat = self.roi_src
        x = torch.cat([roi_crop(f3, img_idx, eb, OPTS["S"], 4), roi_crop(feat, img_idx, eb, OPTS["S"], 8)], 1)
        x = self.g19_roi(x)
        x = self.g19_up(F.interpolate(x, scale_factor=2, mode="nearest"))
        return self.g19_out(x), eb


def roi_target(M, eb):
    """M (K, 224, 224) 0/1，eb (K, 4) → (K, 1, 28, 28) 覆盖比例：56×56 点采样后 2×2 平均。"""
    Wy = interp_matrix(eb[:, 1], eb[:, 3], 2 * OPTS["OUT"], bc.IMG, 1)
    Wx = interp_matrix(eb[:, 0], eb[:, 2], 2 * OPTS["OUT"], bc.IMG, 1)
    t = torch.einsum("ksh,khw,ktw->kst", Wy, M, Wx)[:, None]
    return F.avg_pool2d((t > 0.5).float(), 2)


def extra_loss(model, b, arm):
    dev = b.band.device
    boxes, idx, Ms = [], [], []
    for i, meta in enumerate(b.metas):
        inst = gc.instances(meta["stem"], "band")
        if not inst:
            continue
        fl = gc.flip_flag(b, i, meta, "band")
        bx = np.stack([x[0] for x in inst]).copy()
        M = np.stack([x[1] for x in inst])
        if fl:
            bx[:, [0, 2]] = bc.IMG - bx[:, [2, 0]]
            M = np.ascontiguousarray(M[..., ::-1])
        if model.TARGET == "union":
            M = np.repeat((M.sum(0, keepdims=True) > 0).astype(np.float32), len(M), 0)
        boxes.append(bx); idx += [i] * len(bx); Ms.append(M)
    if not boxes:
        return torch.zeros((), device=dev), {}
    boxes = torch.from_numpy(np.concatenate(boxes)).to(dev)
    logit, eb = model.roi_masks(torch.tensor(idx, device=dev), boxes)
    T = roi_target(torch.from_numpy(np.concatenate(Ms)).to(dev), eb)
    loss = F.binary_cross_entropy_with_logits(logit.float(), T)
    return OPTS["lam_roi"] * loss, {"roi_bce": loss.detach(), "n_roi": float(len(boxes))}


def make_build(cls):
    def build(arm, seed):
        assert arm in ARMS, arm
        return bc.paired(cls, seed, use_attn=True, extra_prefixes=("g19_",), init_seed=seed)
    return build
