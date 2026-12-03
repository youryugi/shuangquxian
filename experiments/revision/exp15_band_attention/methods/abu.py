"""abu（实验 17 第 2 轮）：回归框 ∪ 注意力范围，在网络里完成（不加后处理）。

第 1 轮（abx）去掉了 wh 回归头，框只由实例注意力的范围读出：数据集 2 上好于回归头，数据集 1 上不如。后处理解码（fit / Voronoi）
在三个设置上选中的都是"回归框与 band 区域取并集"，单独的 NMS 只占 +0.003–0.008。这里把并集做进前向：
    回归框 r = 热图格 + offset 头 + wh 头（与 ctxb 相同，另有一项直接的 L1 损失，使它单独也能用）
    实例注意力 w(c, ·) = sigmoid(a + q_c·k / √d + 高斯窗 + β_c)（与 abx 相同），四条边 e = 最大值边缘分布的质量分位
    最终边 = r + g·(λ_out·向外的差 + λ_in·向内的差)，g = sigmoid(10·(max w − 0.5))（注意力为空时退回回归框），
    λ_out 初值 1、λ_in 初值 0（= 并集），两者可学（x、y 各一组）。
trainer 的 wh / offset L1 损失作用在最终框上（中心可以随注意力范围偏移，推理时 off_clip 放宽）。
arm：band / boxarc / boxmask：全图注意力头照旧监督，正样本格的实例注意力用"本 arm 掩码 ∩ 该目标的框（外扩）"监督；
unsup：两者都不监督。四个 arm 都有回归框的直接 L1 损失。推理消融：uniform / gt 换全图注意力 a。"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import abx
from methods.abx import ABXNet, G, P, IMG

ARMS = ("band", "boxmask", "unsup", "boxarc")
OPTS = dict(lam_reg=1.0, gk=10.0)
S = IMG / G      # 8 px / 格


class ABUNet(ABXNet):
    off_clip = 4.0          # tb.predict：最终框中心允许离热图格 ±4 格

    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=True, init_seed=init_seed, **kw)
        self.abx_cal = torch.nn.Parameter(torch.tensor([1.0, 0.0, 1.0, 0.0]))     # (λ_out, λ_in) × (x, y)
        gi = torch.arange(G, dtype=torch.float32)
        yi, xi = torch.meshgrid(gi, gi, indexing="ij")
        self.register_buffer("abu_xi", xi.reshape(1, -1), persistent=False)
        self.register_buffer("abu_yi", yi.reshape(1, -1), persistent=False)

    def _edges(self, m):
        """m (B, 784, 56) ≥ 0 → 质量分位 q / 1 − q 处的两条边（px）。"""
        q, T = abx.OPTS["q"], abx.OPTS["T"]
        cdf = (m @ self.abx_tri) / (m.sum(-1, keepdim=True) + 1e-6)
        lo = torch.sigmoid((q - cdf) / T).sum(-1)
        hi = torch.sigmoid((1.0 - q - cdf) / T).sum(-1) + 1.0
        return lo * (IMG / P), hi * (IMG / P)

    @staticmethod
    def _merge(r1, r2, a1, a2, g, lo, li):
        """回归边 (r1, r2) 与注意力边 (a1, a2)：向外的差乘 λ_out，向内的差乘 λ_in，整体乘门 g。"""
        e1 = r1 - g * (lo * F.relu(r1 - a1) - li * F.relu(a1 - r1))
        e2 = r2 + g * (lo * F.relu(a2 - r2) - li * F.relu(r2 - a2))
        return e1, e2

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
        wh_r = torch.sigmoid(self.wh_head(f).float())                     # (B, 2, 28, 28)，与 ctxb 相同
        off_r = self.offset_head(f).float()
        k = self.abx_key(f3).flatten(2)
        q = self.abx_q(f).flatten(2).transpose(1, 2)
        content = torch.bmm(q, k).float() / math.sqrt(abx.OPTS["d"])
        wn = self.abx_win(f).flatten(2).transpose(1, 2).float()
        s0 = abx.OPTS["sigma0"]
        sx = s0 * torch.exp(wn[..., 0:1].clamp(-2, 2)); sy = s0 * torch.exp(wn[..., 1:2].clamp(-2, 2))
        dx = 16.0 * torch.tanh(wn[..., 2:3]); dy = 16.0 * torch.tanh(wn[..., 3:4])
        geom = -0.5 * (((self.abx_px - self.abx_cx - dx) / sx) ** 2 + ((self.abx_py - self.abx_cy - dy) / sy) ** 2)
        ell = a.flatten(2) + content + geom + wn[..., 4:5]
        w = torch.sigmoid(ell).view(B, G * G, P, P)
        ax1, ax2 = self._edges(w.amax(dim=2)); ay1, ay2 = self._edges(w.amax(dim=3))     # (B, 784)
        g = torch.sigmoid(OPTS["gk"] * (w.flatten(2).amax(dim=-1) - 0.5))
        cx = (self.abu_xi + off_r[:, 0].flatten(1)) * S; cy = (self.abu_yi + off_r[:, 1].flatten(1)) * S
        hw = wh_r[:, 0].flatten(1) * IMG / 2; hh = wh_r[:, 1].flatten(1) * IMG / 2
        c = self.abx_cal
        x1, x2 = self._merge(cx - hw, cx + hw, ax1, ax2, g, c[0], c[1])
        y1, y2 = self._merge(cy - hh, cy + hh, ay1, ay2, g, c[2], c[3])
        wh = (torch.stack([x2 - x1, y2 - y1], dim=1) / IMG).clamp(0.0, 1.0).view(B, 2, G, G)
        off = torch.stack([(x1 + x2) / (2 * S) - self.abu_xi, (y1 + y2) / (2 * S) - self.abu_yi], dim=1).view(B, 2, G, G)
        if self.training:
            self.aux.update(ell=ell, wh_r=wh_r, off_r=off_r)
        return self.heatmap_head(f), wh, off, a_logit


def extra_loss(model, b, arm):
    reg = tb.masked_l1(model.aux["wh_r"], b.wh.float(), b.weight) + tb.masked_l1(model.aux["off_r"], b.off.float(), b.weight)
    loss, info = OPTS["lam_reg"] * reg, {"reg": reg.detach()}
    xl, xi = abx.extra_loss(model, b, arm)
    info.update(xi)
    return loss + xl, info


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(ABUNet, seed, use_attn=True, extra_prefixes=("ctx_", "abx_"), init_seed=seed)
