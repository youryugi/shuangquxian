"""abm（实验 17 第 4 轮）：band 注意力修正回归框（收益要来自注意力本身，不加后处理）。

后处理 fit 的收益来自"用 band 图把回归框补准"（并集；NMS 只占约 0.01）。这里把这一步做成网络里的注意力，而且只由全图 band 图驱动：
    回归框 r_c = 热图格 + offset 头 + wh 头（与 ctxb / 旁路版相同，另有直接的 L1 损失）
    注意力 w(c, p) = σ(s·a(p) + b) · κ_c(p)，κ_c = 回归框向外扩 (μ·边长 + ν) 的软窗（r 不回传梯度）；没有内容项、没有每格预测的窗宽
    四条边 e = w 的最大值边缘分布的质量分位；最终边 = r + g·(λ_out·向外的差 + λ_in·向内的差)，g = σ(gk·(max w − 0.5))
与旁路版（ctxbh）的参数只差 6 个标量：区别只是"band 图在前向里被注意力读出来修正框"。注意力为空（或换成均匀图）时退回回归框。
arm：band / boxarc / boxmask：全图注意力头照旧监督，读出不向图回传梯度；unsup：不监督（图只由框损失训练）。没有实例级监督。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods.ctxb import CtxBNet

ARMS = ("band", "boxmask", "unsup", "boxarc")
OPTS = dict(mu=0.25, nu=4.0, t=2.0, q=0.03, T=0.02, gk=10.0, lam_reg=1.0)
G, P, IMG = 28, 56, 224
S = IMG / G


class ABMNet(CtxBNet):
    off_clip = 4.0
    abm_detach = True
    MU_NU = None            # 子类可覆盖 (μ, ν)

    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super(CtxBNet, self).__init__(use_attn=True, fuse="gate", **kw)
        self._build_ctx(init_seed)
        self.abm_cal = nn.Parameter(torch.tensor([1.0, 0.0, 1.0, 0.0]))      # (λ_out, λ_in) × (x, y)
        self.abm_sb = nn.Parameter(torch.tensor([1.0, 0.0]))
        gi = torch.arange(G, dtype=torch.float32)
        yi, xi = torch.meshgrid(gi, gi, indexing="ij")
        for n, t in (("abm_p", ((torch.arange(P, dtype=torch.float32) + 0.5) * (IMG / P)).view(1, 1, P)),
                     ("abm_xi", xi.reshape(1, -1)), ("abm_yi", yi.reshape(1, -1)), ("abm_tri", torch.triu(torch.ones(P, P)))):
            self.register_buffer(n, t, persistent=False)

    def _edges(self, m):
        q, T = OPTS["q"], OPTS["T"]
        cdf = (m @ self.abm_tri) / (m.sum(-1, keepdim=True) + 1e-6)
        lo = torch.sigmoid((q - cdf) / T).sum(-1)
        hi = torch.sigmoid((1.0 - q - cdf) / T).sum(-1) + 1.0
        return lo * (IMG / P), hi * (IMG / P)

    def _win(self, e1, e2, m):
        t = OPTS["t"]
        lo = (e1 - m).detach().unsqueeze(-1); hi = (e2 + m).detach().unsqueeze(-1)
        return torch.sigmoid((self.abm_p - lo) / t) * torch.sigmoid((hi - self.abm_p) / t)        # (B, 784, 56)

    @staticmethod
    def _merge(r1, r2, a1, a2, g, lo, li):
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
        if self.abm_detach:
            a = a.detach()               # 有监督的 arm：图只由掩码监督训练，读出不回传（否则框损失会把图整体压低，冒烟时 band IoU = 0）
        A = torch.sigmoid(self.abm_sb[0] * a + self.abm_sb[1])[:, 0]              # (B, 56, 56)：行 y、列 x
        B = f.shape[0]
        wh_r = torch.sigmoid(self.wh_head(f).float()); off_r = self.offset_head(f).float()
        cx = (self.abm_xi + off_r[:, 0].flatten(1)) * S; cy = (self.abm_yi + off_r[:, 1].flatten(1)) * S
        hw = wh_r[:, 0].flatten(1) * IMG / 2; hh = wh_r[:, 1].flatten(1) * IMG / 2
        # 回归框只由自己的 L1 损失训练（= 旁路版的回归头）；最终框的损失只训练读出的标量（不监督的 arm 还训练图）。
        # 第一次筛选时没有这一步，回归头被读出的损失带坏（回归损失停在 0.8，验证集 F1 0.13）。
        cx, cy, hw, hh = cx.detach(), cy.detach(), hw.detach(), hh.detach()
        mu, nu = self.MU_NU or (OPTS["mu"], OPTS["nu"])
        kx = self._win(cx - hw, cx + hw, mu * 2 * hw + nu); ky = self._win(cy - hh, cy + hh, mu * 2 * hh + nu)
        mx = (A.unsqueeze(1) * ky.unsqueeze(-1)).amax(dim=2) * kx                # (B, 784, 56)：每列在窗内的最大值
        my = (A.unsqueeze(1) * kx.unsqueeze(-2)).amax(dim=3) * ky                # (B, 784, 56)：每行在窗内的最大值
        ax1, ax2 = self._edges(mx); ay1, ay2 = self._edges(my)
        g = torch.sigmoid(OPTS["gk"] * (mx.amax(dim=-1) - 0.5))
        c = self.abm_cal
        x1, x2 = self._merge(cx - hw, cx + hw, ax1, ax2, g, c[0], c[1])
        y1, y2 = self._merge(cy - hh, cy + hh, ay1, ay2, g, c[2], c[3])
        wh = (torch.stack([x2 - x1, y2 - y1], dim=1) / IMG).clamp(0.0, 1.0).view(B, 2, G, G)
        off = torch.stack([(x1 + x2) / (2 * S) - self.abm_xi, (y1 + y2) / (2 * S) - self.abm_yi], dim=1).view(B, 2, G, G)
        if self.training:
            self.aux.update(wh_r=wh_r, off_r=off_r)
        return self.heatmap_head(f), wh, off, a_logit


def extra_loss(model, b, arm):
    reg = tb.masked_l1(model.aux["wh_r"], b.wh.float(), b.weight) + tb.masked_l1(model.aux["off_r"], b.off.float(), b.weight)
    return OPTS["lam_reg"] * reg, {"reg": reg.detach()}


def build(arm, seed, cls=ABMNet):
    assert arm in ARMS, arm
    m = bc.paired(cls, seed, use_attn=True, extra_prefixes=("ctx_", "abm_"), init_seed=seed)
    m.abm_detach = arm != "unsup"        # 不监督：图只能由框损失训练
    return m
