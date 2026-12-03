"""abx（实验 17）：框由注意力读出（attention-as-box）。

动机：band 的优势在定位——band 像素落在回波上，后处理从 band 图的范围读框（fit / Voronoi）才有收益。这里把"读框"做进网络，
并且让它就是注意力：每个检测格 c 对 56×56 的像素做一次注意力，
    ℓ(c, p) = a(p) + q_c·k_p / √d − ½[((x_p − x_c − dx_c)/σx_c)² + ((y_p − y_c − dy_c)/σy_c)²] + β_c ，  w = sigmoid(ℓ)
a = 全图 band 注意力头的 logit（论文原来的注意力头）；q / k = 检测特征和 f3 的投影；高斯窗的中心偏移和宽度由该格预测。
框的宽高 = 注意力 w(c, ·) 覆盖的范围：对 x、y 各取最大值边缘分布，按质量分位（q, 1 − q）读出左右 / 上下边界（可微，矩阵乘实现，
没有索引 / cumsum / scatter）。**没有 wh 回归头**：trainer 的 wh L1 损失直接作用在读出的范围上。中心仍由热图 + offset 头给出。
检测通路 = ctxb（上下文块，初始化与 ctxb 相同）。
arm：band / boxarc / boxmask：全图注意力头照旧监督（trainer，BCE + Dice 0.7）；正样本格的实例注意力 w(c, ·) 用
"本 arm 的掩码 ∩ 该目标的框（外扩 dilate）"监督（BCE + Dice，lam_inst）。unsup：两者都不监督，注意力只由 wh 损失训练。
推理消融：uniform / gt 换的是全图注意力 a（经 consume）。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods.ctxb import CtxBNet
from methods.pbt import _conv_gn

ARMS = ("band", "boxmask", "unsup", "boxarc")
OPTS = dict(d=32, sigma0=24.0, q=0.03, T=0.02, lam_inst=0.7, dilate=4.0)
G, P, IMG = 28, 56, 224


class ABXNet(CtxBNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super(CtxBNet, self).__init__(use_attn=True, fuse="gate", **kw)     # attn_head 与 off_band / pbtr 同初始化
        self._build_ctx(init_seed)                                           # ctx_* 与 ctxb 同初始化（seed + 20000）
        torch.manual_seed(init_seed + 40000)
        d = OPTS["d"]
        self.abx_key = nn.Sequential(*_conv_gn(tb.BASE_CH * 4, d, 8))
        self.abx_q = nn.Conv2d(tb.BASE_CH * 8, d, 1)
        self.abx_win = nn.Conv2d(tb.BASE_CH * 8, 5, 1)
        nn.init.zeros_(self.abx_win.weight); nn.init.zeros_(self.abx_win.bias)
        self.abx_cal = nn.Parameter(torch.tensor([1.0, 0.0, 1.0, 0.0]))     # 宽、高各一组 (α, β·4 px)
        pc = (torch.arange(P, dtype=torch.float32) + 0.5) * (IMG / P)
        py, px = torch.meshgrid(pc, pc, indexing="ij")
        gc = torch.arange(G, dtype=torch.float32) * (IMG / G)                # tb.encode：格 (xi, yi) ↔ 像素 (8 xi, 8 yi)
        gy, gx = torch.meshgrid(gc, gc, indexing="ij")
        for n, t in (("abx_px", px.reshape(1, 1, -1)), ("abx_py", py.reshape(1, 1, -1)),
                     ("abx_cx", gx.reshape(1, -1, 1)), ("abx_cy", gy.reshape(1, -1, 1)),
                     ("abx_tri", torch.triu(torch.ones(P, P)))):             # cdf_j = Σ_{i ≤ j} m_i  =  m @ triu
            self.register_buffer(n, t, persistent=False)

    def _extent(self, m):
        """m (B, 784, 56) ≥ 0 → 覆盖范围（px）：质量分位 q 到 1 − q 之间的格数 × 4。"""
        q, T = OPTS["q"], OPTS["T"]
        cdf = (m @ self.abx_tri) / (m.sum(-1, keepdim=True) + 1e-6)
        lo = torch.sigmoid((q - cdf) / T).sum(-1)
        hi = torch.sigmoid((1.0 - q - cdf) / T).sum(-1) + 1.0
        return (hi - lo) * (IMG / P)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        r = self.ctx_stem(feat)
        for blk in self.ctx_blocks:
            r = r + blk(r)
        f = self.ctx_fuse(torch.cat([feat, r], dim=1))
        a_logit = self.attn_head(f3)
        if getattr(self, "attn_override", None) is None:
            a = a_logit.float()
        else:
            Ao = bc.consume(self, torch.sigmoid(a_logit.float()), band).float().clamp(1e-4, 1 - 1e-4)
            a = torch.log(Ao) - torch.log1p(-Ao)
        B = f.shape[0]
        k = self.abx_key(f3).flatten(2)                                   # (B, d, 3136)
        q = self.abx_q(f).flatten(2).transpose(1, 2)                      # (B, 784, d)
        content = torch.bmm(q, k).float() / math.sqrt(OPTS["d"])          # (B, 784, 3136)
        wn = self.abx_win(f).flatten(2).transpose(1, 2).float()           # (B, 784, 5)
        sx = OPTS["sigma0"] * torch.exp(wn[..., 0:1].clamp(-2, 2)); sy = OPTS["sigma0"] * torch.exp(wn[..., 1:2].clamp(-2, 2))
        dx = 16.0 * torch.tanh(wn[..., 2:3]); dy = 16.0 * torch.tanh(wn[..., 3:4])
        geom = -0.5 * (((self.abx_px - self.abx_cx - dx) / sx) ** 2 + ((self.abx_py - self.abx_cy - dy) / sy) ** 2)
        ell = a.flatten(2) + content + geom + wn[..., 4:5]                # (B, 784, 3136)
        w = torch.sigmoid(ell).view(B, G * G, P, P)
        ex = self._extent(w.amax(dim=2)); ey = self._extent(w.amax(dim=3))   # (B, 784)
        c = self.abx_cal
        wh = torch.stack([c[0] * ex + c[1] * 4.0, c[2] * ey + c[3] * 4.0], dim=1) / IMG
        wh = wh.clamp(0.0, 1.0).view(B, 2, G, G)
        if self.training:
            self.aux["ell"] = ell
        return self.heatmap_head(f), wh, self.offset_head(f), a_logit


def extra_loss(model, b, arm):
    ell = model.aux["ell"]
    zero = torch.zeros((), device=ell.device)
    if arm == "unsup":
        return zero, {}
    pos = (b.weight[:, 0] > 0).float().flatten(1)                          # (B, 784)
    gi = torch.arange(G, device=ell.device, dtype=torch.float32)
    yi, xi = torch.meshgrid(gi, gi, indexing="ij")
    cx = ((xi + b.off[:, 0].float()) * (IMG / G)).flatten(1).unsqueeze(-1)   # (B, 784, 1)
    cy = ((yi + b.off[:, 1].float()) * (IMG / G)).flatten(1).unsqueeze(-1)
    hw = (b.wh[:, 0].float() * IMG / 2).flatten(1).unsqueeze(-1) + OPTS["dilate"]
    hh = (b.wh[:, 1].float() * IMG / 2).flatten(1).unsqueeze(-1) + OPTS["dilate"]
    inbox = ((model.abx_px >= cx - hw) & (model.abx_px <= cx + hw) & (model.abx_py >= cy - hh) & (model.abx_py <= cy + hh)).float()
    tgt = inbox * (b.band[:, :1].float().flatten(2) > 0.5).float()         # (B, 784, 3136)
    bce = F.binary_cross_entropy_with_logits(ell, tgt, reduction="none").mean(-1)
    p = torch.sigmoid(ell)
    dice = 1.0 - (2.0 * (p * tgt).sum(-1) + 1.0) / (p.sum(-1) + tgt.sum(-1) + 1.0)
    loss = ((bce + dice) * pos).sum() / pos.sum().clamp(min=1.0)
    return OPTS["lam_inst"] * loss, {"inst": loss.detach()}


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(ABXNet, seed, use_attn=True, extra_prefixes=("ctx_", "abx_"), init_seed=seed)
