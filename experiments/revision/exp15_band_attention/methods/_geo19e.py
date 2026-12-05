"""实验 19 第 5 轮：band 引导的特征联结——band 告诉网络"哪些局部特征属于同一条双曲线、它们之间怎么联系"（methods/dva.py、dga.py、iva.py）。

网络 = 论文原方法 orig（f3 → 注意力头 A，56×56，并集 band 监督；concat 融合）+：
  - 几何头 g19_geo（f3 → 3×3 128→64 → 3×3 64→64 → 1×1 → 5 通道，与第 1 轮 ogeo 相同的目标和损失）：
    每格 (dx, dy) = 到所属双曲线顶点的偏移 / 32 px、log slope、单位切线 (tx, ty)。
  - 特征联结：H = A ⊙ P（P = f3 经 1×1 投影到 64 通道）。每格 p 沿 8 个方向 θ_d = dπ/8、各取 k = −4…4 格（±16 px）的邻居 q：
        权重 a(p, q) = A(q) · exp(−‖v(p) − v(q)‖² / 2σ²)（VOTE；σ = 8 px；v = 格中心 + 预测的顶点偏移 = 这一格投票的顶点）
        G_d(p) = Σ_k a(p, q_k) H(q_k) / Σ_k a(p, q_k)
        G(p)   = Σ_d w_d(p) G_d(p)，w_d = softmax_d(κ cos 2(φ(p) − θ_d))（DIR；φ = 预测切线的角度，κ = 4）
    → 平均池化到 28×28 → g19_inj（1×1，64→256，**零初始化**）加到融合后的检测特征上：初始时与 orig 逐参数相同。
    几何输出不 detach：检测损失经过联结反传到几何头和注意力头。
变体：dva = DIR + VOTE；dga = DIR（没有同实例亲和度）；iva = VOTE、8 个方向等权（没有方向）。
arm：band（A 用并集 band、几何用 HBAT 曲线）/ boxmask（A 用填实框、几何用框反推的伪曲线）。
推理消融（model.dir_override = "uniform" 方向等权；model.vote_override = "off" 去掉亲和度；attn_override 同 ba_common）。
平移用 pad + 切片（确定性，可导），不用 grid_sample。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import _geo19 as g

ARMS = ("band", "boxmask")
OPTS = dict(lam_geo=0.5, C=64, K=4, ndir=8, kappa=4.0, sigma=8.0)


def _cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def _offsets():
    out = []
    for d in range(OPTS["ndir"]):
        th = math.pi * d / OPTS["ndir"]
        ks = sorted({(round(k * math.sin(th)), round(k * math.cos(th))) for k in range(-OPTS["K"], OPTS["K"] + 1)})
        out.append(ks)
    return out


OFFS = _offsets()


class LinkNet(tb.AttnBBoxNet):
    DIR, VOTE = True, True

    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super().__init__(use_attn=True, fuse="concat", **kw)
        torch.manual_seed(init_seed + 20000)
        B, C = tb.BASE_CH, OPTS["C"]
        self.g19_geo = nn.Sequential(_cbr(B * 4, 64), _cbr(64, 64), nn.Conv2d(64, 5, 1))
        self.g19_proj = nn.Sequential(nn.Conv2d(B * 4, C, 1, bias=False), nn.BatchNorm2d(C), nn.ReLU(inplace=True))
        self.g19_inj = nn.Conv2d(C, B * 8, 1)
        nn.init.zeros_(self.g19_inj.weight); nn.init.zeros_(self.g19_inj.bias)
        self.aux, self.dir_override, self.vote_override = {}, None, None

    def link(self, P, A, geo):
        Bn, C, H, W = P.shape
        K = OPTS["K"]
        Hf = A * P
        cell = (torch.arange(H, device=P.device, dtype=torch.float32) + 0.5) * bc.S_ATT
        vx = cell[None, None, :] + geo[:, 0].float() * g.OPTS["off_scale"]
        vy = cell[None, :, None] + geo[:, 1].float() * g.OPTS["off_scale"]
        V = torch.stack([vx, vy], 1)
        pad = lambda t: F.pad(t, (K, K, K, K))  # noqa: E731
        Hp, Ap, Vp = pad(Hf), pad(A), pad(V)
        use_vote = self.VOTE and self.vote_override != "off"
        use_dir = self.DIR and self.dir_override != "uniform"
        if use_dir:
            t = F.normalize(geo[:, 3:5].float(), dim=1, eps=1e-6)
            phi = torch.atan2(t[:, 1], t[:, 0])
            th = torch.tensor([math.pi * d / OPTS["ndir"] for d in range(OPTS["ndir"])], device=P.device)
            w = torch.softmax(OPTS["kappa"] * torch.cos(2 * (phi[:, None] - th[None, :, None, None])), dim=1)
        G = 0.0
        for d, offs in enumerate(OFFS):
            num, den = 0.0, 1e-4
            for dy, dx in offs:
                sl = (..., slice(K + dy, K + dy + H), slice(K + dx, K + dx + W))
                a = Ap[sl]
                if use_vote:
                    a = a * torch.exp(-((V - Vp[sl]) ** 2).sum(1, keepdim=True) / (2 * OPTS["sigma"] ** 2))
                num = num + a * Hp[sl]; den = den + a
            Gd = num / den
            G = G + (w[:, d:d + 1] * Gd if use_dir else Gd / OPTS["ndir"])
        return G

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        geo = self.g19_geo(f3)
        G = self.link(self.g19_proj(f3).float(), A.float(), geo)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1)) + self.g19_inj(F.avg_pool2d(G, 2).to(feat.dtype))
        if self.training:
            self.aux["geo"] = geo
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def extra_loss(model, b, arm):
    T = g.batch_targets(b, arm)
    lo, ls, lt = g.geo_loss(model.aux["geo"], T["geo"], T["valid"])
    return OPTS["lam_geo"] * (lo + ls + lt), dict(geo_off=lo.detach(), geo_slope=ls.detach(), geo_tan=lt.detach())


def make_build(cls):
    def build(arm, seed):
        assert arm in ARMS, arm
        return bc.paired(cls, seed, use_attn=True, extra_prefixes=("g19_",), init_seed=seed)
    return build
