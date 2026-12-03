"""实验 15 的公共工具：方法插件（methods/<名字>.py）共用。

方法插件的约定（train_ba.py 按这个调用）：
  ARMS                     支持的 arm，取自 ("band", "boxmask", "unsup", "none")
  build(arm, seed)         返回 nn.Module。forward(x, band=None) 必须返回 (hm_logit, wh, off, a_logit)（与 tb.predict 兼容）；
                           训练时额外的中间量放进 self.aux（dict），供 extra_loss 用。推理时 band=None（除非做 "gt" 消融）。
                           用 paired(...) 建模型：主干和三个检测头与实验 12 同 seed 的 baseline 逐参数相同，
                           注意力头 / 融合层与实验 12 的 off_band 相同（seed + 10000），新模块在 __init__ 里先 torch.manual_seed(seed + 20000)。
                           预测的注意力图在被网络使用的地方必须经过 consume(self, A, band)，推理时的消融（uniform / zero / gt）靠它。
  extra_loss(model, b, arm)  可选。b = Batch（见下）；返回 (loss 张量, {名字: float})。unsup / none arm 拿到的 band 全是 0。
  OPTS                     可选，dict：方法自己的超参数（开跑前定死），可用 --opt key=value 覆盖（只用于冒烟测试）。

arm 的含义（每个方法同一套）：band = 注意力用 HBAT band 监督；boxmask = 同一结构，监督换成填实的框；
unsup = 同一结构，注意力分支不监督（不给任何 band / 框掩码）；none = 方法自己定义的无注意力版本（可以没有）。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    if str(REV / p) not in sys.path:
        sys.path.insert(0, str(REV / p))
import train_basic as tb  # noqa: E402

IMG = 224          # 输入
S_DET = 8          # 检测格步长（28×28）
S_ATT = 4          # 注意力步长（56×56）
G_DET = IMG // S_DET
G_ATT = IMG // S_ATT
MID = tb.BASE_CH * 8   # bottleneck 通道数 256
F3 = tb.BASE_CH * 4    # f3 通道数 128


def paired(model_cls, seed, use_attn=True, extra_prefixes=(), **kw):
    """按实验 12 的配对规则建模型：model_cls(use_attn=..., **kw)，必须是 tb.AttnBBoxNet 的子类（in_ch / base_ch 用默认值 1 / 32）。
    新模块在 model_cls.__init__ 里先 torch.manual_seed(seed + 20000) 再建（需要 seed 就通过 kw 传进去），参数名前缀列进 extra_prefixes。"""
    torch.manual_seed(seed)
    shared = tb.AttnBBoxNet(in_ch=1, base_ch=tb.BASE_CH, use_attn=False, fuse="concat")
    torch.manual_seed(seed + 10000 if use_attn else seed)
    model = model_cls(use_attn=use_attn, **kw)
    res = model.load_state_dict(shared.state_dict(), strict=False)
    ok = ("attn_head.", "fuse_conv.") + tuple(extra_prefixes)
    assert not res.unexpected_keys, res
    bad = [k for k in res.missing_keys if not k.startswith(ok)]
    assert not bad, f"未配对的参数（请加进 extra_prefixes）：{bad[:8]}"
    return model.to(tb.device)


def consume(model, A, band=None):
    """A：(B, 1, h, w) ∈ [0, 1]，网络里被使用的注意力图。推理消融：
    uniform = 换成每张图的空间均值（保留总量、去掉位置信息）；zero = 全 0；gt = 换成给的 band（按 A 的尺寸面积插值）。"""
    mode = getattr(model, "attn_override", None)
    if mode is None:
        return A
    if mode == "uniform":
        return A.mean(dim=(2, 3), keepdim=True).expand_as(A).contiguous()
    if mode == "zero":
        return torch.zeros_like(A)
    if mode == "gt":
        assert band is not None, "gt 消融需要传 band"
        g = band[:, :1].to(A.dtype)
        if g.shape[-2:] != A.shape[-2:]:
            g = F.interpolate(g, size=A.shape[-2:], mode="area")
        return g
    raise ValueError(mode)


@dataclass
class Batch:
    img: torch.Tensor      # (B, 1, 224, 224)
    hm: torch.Tensor       # (B, 1, 28, 28)
    wh: torch.Tensor       # (B, 2, 28, 28)，归一化到 [0, 1]
    off: torch.Tensor      # (B, 2, 28, 28)
    weight: torch.Tensor   # (B, 1, 28, 28)：正样本格的权重（框中心正样本 = 1）
    band: torch.Tensor     # (B, 1, 56, 56)：本 arm 的监督掩码（band / 框）；unsup / none 全 0
    metas: list
    _boxes: list = field(default=None, repr=False)

    def boxes(self):
        """每张图的真值框 (n, 4)，输入坐标（224），已随翻转一起翻——从 wh / off / weight 目标反推（框中心正样本时精确）。"""
        if self._boxes is None:
            self._boxes = boxes_from_targets(self.wh, self.off, self.weight)
        return self._boxes


def boxes_from_targets(wh, off, weight):
    out = []
    for b in range(wh.shape[0]):
        ys, xs = torch.nonzero(weight[b, 0] > 0, as_tuple=True)
        if len(ys) == 0:
            out.append(torch.zeros((0, 4), device=wh.device))
            continue
        cx = (xs.float() + off[b, 0, ys, xs].float()) * S_DET
        cy = (ys.float() + off[b, 1, ys, xs].float()) * S_DET
        w = wh[b, 0, ys, xs].float() * IMG
        h = wh[b, 1, ys, xs].float() * IMG
        bx = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        # 同一目标多个正样本格（顶点正样本时）会重复：去重
        out.append(torch.unique(torch.round(bx * 4) / 4, dim=0))
    return out


def box_masks(boxes, size, stride, dilate=0.0):
    """boxes (n, 4) 输入坐标 → (n, size, size) 的 0/1 掩码（格中心落在框内，框外扩 dilate 像素）。"""
    c = (torch.arange(size, device=boxes.device, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    x1, y1, x2, y2 = [boxes[:, i, None, None] for i in range(4)]
    return ((xx >= x1 - dilate) & (xx <= x2 + dilate) & (yy >= y1 - dilate) & (yy <= y2 + dilate)).float()


def instance_masks(band, boxes, dilate=4.0):
    """band (1, 56, 56) 掩码 + 本图真值框 (n, 4) → 每个目标自己的 band (n, 56, 56)、归属图 owner (56, 56)（−1 = 背景）。
    band 像素归给包含它的最小的框（框外扩 dilate 像素）；不在任何框里的 band 像素 owner = −1。"""
    n = boxes.shape[0]
    size = band.shape[-1]
    owner = torch.full((size, size), -1, dtype=torch.long, device=band.device)
    if n == 0:
        return torch.zeros((0, size, size), device=band.device), owner
    inside = box_masks(boxes, size, IMG / size, dilate)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    on = band[0] > 0.5
    for i in torch.argsort(area, descending=True).tolist():     # 小框后写，覆盖大框
        owner[(inside[i] > 0) & on] = i
    inst = torch.stack([(owner == i).float() for i in range(n)])
    return inst, owner
