"""abv（实验 17 第 3 轮）：abx + 检测之间的竞争（网络内的软 Voronoi）。

第 1 轮（abx）在目标密集的数据集 1 上读出的框过宽（验证集上 宽比 的 75 分位 2.8）：每个检测格的实例注意力各算各的 sigmoid，
相邻目标的 band 像素没有归属。后处理解码靠 Voronoi（band 像素归最近的检测）解决这一点。这里把它做成注意力里的归一化：
    comp(c, p) = K(c, p) / (K(c, p) + Σ_{c' ∉ 3×3 邻域(c)} h_c'·K(c', p) + bg)，  K = exp(−dist² / 2τ²)
h = 热图峰值（3×3 NMS、≥ h_min，不回传梯度），自己按 1 计；bg = exp(−R² / 2τ²)（离所有检测都远于 R 的像素不归任何检测）。
实例注意力 w(c, p) = sigmoid(a + q_c·k / √d + 高斯窗 + β_c) · comp(c, p)，其余（范围读出、没有 wh 回归头、监督方式）与 abx 相同。
arm、推理消融与 abx 相同；实例注意力的监督改为直接作用在 w 上（BCE + Dice）。"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import ba_common as bc
from methods import abx
from methods.abx import ABXNet, G, P, IMG

ARMS = ("band", "boxmask", "unsup", "boxarc")
OPTS = dict(tau=8.0, R=64.0, h_min=0.1)


class ABVNet(ABXNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=True, init_seed=init_seed, **kw)
        d2 = (self.abx_px[0] - self.abx_cx[0]) ** 2 + (self.abx_py[0] - self.abx_cy[0]) ** 2      # (784, 3136)
        self.register_buffer("abv_K", torch.exp(-d2 / (2 * OPTS["tau"] ** 2)), persistent=False)
        gi = torch.arange(G)
        yi, xi = torch.meshgrid(gi, gi, indexing="ij")
        xi, yi = xi.reshape(-1), yi.reshape(-1)
        near = ((xi[:, None] - xi[None, :]).abs() <= 1) & ((yi[:, None] - yi[None, :]).abs() <= 1)
        self.register_buffer("abv_far", (~near).float(), persistent=False)                         # (784, 784)
        self.abv_bg = math.exp(-OPTS["R"] ** 2 / (2 * OPTS["tau"] ** 2))

    def _comp(self, hm_logit):
        h = torch.sigmoid(hm_logit.detach().float())
        hp = h * (h >= F.max_pool2d(h, 3, stride=1, padding=1)).float()
        hp = (hp * (hp >= OPTS["h_min"]).float()).flatten(1)                                        # (B, 784)
        others = (self.abv_far.unsqueeze(0) * hp.unsqueeze(1)) @ self.abv_K                         # (B, 784, 3136)
        K = self.abv_K.unsqueeze(0)
        return K / (K + others + self.abv_bg)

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
        hm_logit = self.heatmap_head(f)
        k = self.abx_key(f3).flatten(2)
        q = self.abx_q(f).flatten(2).transpose(1, 2)
        content = torch.bmm(q, k).float() / math.sqrt(abx.OPTS["d"])
        wn = self.abx_win(f).flatten(2).transpose(1, 2).float()
        s0 = abx.OPTS["sigma0"]
        sx = s0 * torch.exp(wn[..., 0:1].clamp(-2, 2)); sy = s0 * torch.exp(wn[..., 1:2].clamp(-2, 2))
        dx = 16.0 * torch.tanh(wn[..., 2:3]); dy = 16.0 * torch.tanh(wn[..., 3:4])
        geom = -0.5 * (((self.abx_px - self.abx_cx - dx) / sx) ** 2 + ((self.abx_py - self.abx_cy - dy) / sy) ** 2)
        ell = a.flatten(2) + content + geom + wn[..., 4:5]
        wf = torch.sigmoid(ell) * self._comp(hm_logit)                                              # (B, 784, 3136)
        w = wf.view(B, G * G, P, P)
        ex = self._extent(w.amax(dim=2)); ey = self._extent(w.amax(dim=3))
        c = self.abx_cal
        wh = torch.stack([c[0] * ex + c[1] * 4.0, c[2] * ey + c[3] * 4.0], dim=1) / IMG
        wh = wh.clamp(0.0, 1.0).view(B, 2, G, G)
        if self.training:
            self.aux["w"] = wf
        return hm_logit, wh, self.offset_head(f), a_logit


def extra_loss(model, b, arm):
    w = model.aux["w"]
    zero = torch.zeros((), device=w.device)
    if arm == "unsup":
        return zero, {}
    pos = (b.weight[:, 0] > 0).float().flatten(1)
    gi = torch.arange(G, device=w.device, dtype=torch.float32)
    yi, xi = torch.meshgrid(gi, gi, indexing="ij")
    cx = ((xi + b.off[:, 0].float()) * (IMG / G)).flatten(1).unsqueeze(-1)
    cy = ((yi + b.off[:, 1].float()) * (IMG / G)).flatten(1).unsqueeze(-1)
    hw = (b.wh[:, 0].float() * IMG / 2).flatten(1).unsqueeze(-1) + abx.OPTS["dilate"]
    hh = (b.wh[:, 1].float() * IMG / 2).flatten(1).unsqueeze(-1) + abx.OPTS["dilate"]
    inbox = ((model.abx_px >= cx - hw) & (model.abx_px <= cx + hw) & (model.abx_py >= cy - hh) & (model.abx_py <= cy + hh)).float()
    tgt = inbox * (b.band[:, :1].float().flatten(2) > 0.5).float()
    wc = w.clamp(1e-6, 1 - 1e-6)
    bce = -(tgt * torch.log(wc) + (1 - tgt) * torch.log1p(-wc)).mean(-1)
    dice = 1.0 - (2.0 * (w * tgt).sum(-1) + 1.0) / (w.sum(-1) + tgt.sum(-1) + 1.0)
    loss = ((bce + dice) * pos).sum() / pos.sum().clamp(min=1.0)
    return abx.OPTS["lam_inst"] * loss, {"inst": loss.detach()}


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(ABVNet, seed, use_attn=True, extra_prefixes=("ctx_", "abx_"), init_seed=seed)
