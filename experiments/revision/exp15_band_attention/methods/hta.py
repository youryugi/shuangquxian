"""HTA：以检测格为中心的双曲线模板注意力（design.json proposals[7]）。

每个 28×28 检测格都在同一个固定模板库（6 个斜率 × 9 个半宽 = 54 个 HBAT 曲线，框中心落在该格上，见 _hta_bank.py）
上读预测的 band 图 A（detach）：
  r_m   = blur(A)(p_m) − max(A(p_m − δ), A(p_m + δ))        沿曲线 17 个点的脊对比（填实区域 ≤ 0，常数图 = 0）
  S_t   = mean_core(r) − γ·mean_beyond(blur A)               末端检测（曲线两端之外应该没有 band）；无效模板 S = −1
  α     = softmax_t(S / τ)（只在有效模板上），conf = max_t S，lwh = Σ α·log wh_t，ent = 熵(α)
G = [S (54), conf, lwh (2), ent]（B, 58, 28, 28）以三种方式进检测头：
  feat += hta_proj(G)（残差，最后 BN 的 γ 零初始化）；hm += hta_beta·conf（β 初值 0）；
  wh = (1 − g)·wh_net + g·exp(lwh)，g = sigmoid(hta_gate(G))（权重 0、偏置 −4）；没有有效模板的格（第 0 行 / 列）g = 0。
原注意力头和 concat 融合保留；A 只经一次 consume()，融合和模板读取用的是同一张图（推理消融同时替换两处）。
没有额外损失（不做模板监督：unsup arm 不能拿到任何由掩码推出的目标）。extra_loss 只记录 β / g / 残差幅度，损失为 0。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb

from ._hta_bank import build_bank

ARMS = ("band", "boxmask", "unsup")
OPTS = dict(delta=18.0,     # 侧翼距离（像素）
            gamma=0.5,      # 越端点惩罚
            tau=0.01,       # 模板 softmax 温度
            th0=14.0,       # HBAT 厚度（模板框）
            drop_p=0.25,    # 训练时 A 的 2×2 像素块（= 1 个检测格）dropout，只作用于模板读取
            detach=True)    # 模板读取不回传到注意力头

N_G = 58


def _blur(A):
    """可分离 [.25, .5, .25]，replicate 边界（用 cat 实现，反传确定性）。A (B, 1, H, W)。"""
    P = torch.cat([A[..., :1, :], A, A[..., -1:, :]], dim=-2)
    A = 0.25 * P[..., :-2, :] + 0.5 * P[..., 1:-1, :] + 0.25 * P[..., 2:, :]
    P = torch.cat([A[..., :1], A, A[..., -1:]], dim=-1)
    return 0.25 * P[..., :-2] + 0.5 * P[..., 1:-1] + 0.25 * P[..., 2:]


class HTANet(tb.AttnBBoxNet):
    def __init__(self, use_attn=True, fuse="concat", hta_seed=0, **kw):
        super().__init__(use_attn=use_attn, fuse=fuse, **kw)
        assert use_attn and fuse == "concat"
        torch.manual_seed(hta_seed + 20000)
        mid = bc.MID
        self.hta_proj = nn.Sequential(nn.Conv2d(N_G, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                      nn.Conv2d(64, mid, 1, bias=False), nn.BatchNorm2d(mid))
        nn.init.zeros_(self.hta_proj[-1].weight)
        self.hta_gate = nn.Conv2d(N_G, 1, 1)
        nn.init.zeros_(self.hta_gate.weight); nn.init.constant_(self.hta_gate.bias, -4.0)
        self.hta_beta = nn.Parameter(torch.zeros(()))
        self.hta_seed = hta_seed + 30000
        self._hta_gen = None

        bk = build_bank(float(OPTS["delta"]), float(OPTS["th0"]))
        n = bc.G_ATT * bc.G_ATT
        # 一次 gather：源 = cat[blur(A), A]（B, 2·3136）；核心点 / 越端点读 blur(A)，侧翼读 A
        idx = torch.cat([torch.from_numpy(bk["i_on"]), torch.from_numpy(bk["i_up"]) + n,
                         torch.from_numpy(bk["i_dn"]) + n, torch.from_numpy(bk["i_b"])], dim=-1).long()
        self.n_core, self.n_b = bk["i_on"].shape[-1], bk["i_b"].shape[-1]
        self.register_buffer("hta_idx", idx.reshape(1, -1), persistent=False)            # (1, 784·54·57)
        self.idx_shape = tuple(idx.shape)                                                   # (784, 54, 57)
        self.register_buffer("hta_v_on", torch.from_numpy(bk["v_on"]), persistent=False)   # (784, 54, 17)
        self.register_buffer("hta_v_b", torch.from_numpy(bk["v_b"]), persistent=False)     # (784, 54, 6)
        self.register_buffer("hta_valid", torch.from_numpy(bk["valid"]), persistent=False) # (784, 54)
        wh = (bk["box"][..., 2:] - bk["box"][..., :2]) / bc.IMG
        lwh = torch.from_numpy(wh).float().clamp_min(1.0 / bc.IMG).log() * torch.from_numpy(bk["valid"])[..., None]
        self.register_buffer("hta_lwh", lwh, persistent=False)                             # (784, 54, 2)
        # 有至少一个有效模板的格（第 0 行、第 0 列共 55 格没有：框中心不可能落在 x = 0 或 y = 0）。
        # 这些格的掩码 softmax 无定义（α 全 0 → exp(lwh) = 1 = 整图框），wh 门在这里关死：没有模板就不混入模板框。
        has = torch.from_numpy(bk["valid"]).any(-1).reshape(1, 1, bc.G_DET, bc.G_DET)
        self.register_buffer("hta_has", has, persistent=False)                             # (1, 1, 28, 28) bool

    # ── 模板读取（fp32，无参数） ──
    def template_scores(self, A):
        """A (B, 1, 56, 56) fp32 → S (B, 784, 54)。"""
        B = A.shape[0]
        Af = A.reshape(B, -1)
        src = torch.cat([_blur(A).reshape(B, -1), Af], dim=1)
        vals = torch.gather(src, 1, self.hta_idx.expand(B, -1)).view(B, *self.idx_shape)
        k = self.n_core
        on, up, dn, bey = vals[..., :k], vals[..., k:2 * k], vals[..., 2 * k:3 * k], vals[..., 3 * k:]
        r = on - torch.maximum(up, dn)
        v, vb = self.hta_v_on, self.hta_v_b
        core = (r * v).sum(-1) / v.sum(-1).clamp_min(1.0)
        beyond = (bey * vb).sum(-1) / vb.sum(-1).clamp_min(1.0)
        S = core - float(OPTS["gamma"]) * beyond
        return torch.where(self.hta_valid, S, torch.full_like(S, -1.0))

    def template_features(self, A):
        """A (B, 1, 56, 56) → G (B, 58, 28, 28)、conf (B, 1, 28, 28)、lwh (B, 2, 28, 28)。"""
        B = A.shape[0]
        S = self.template_scores(A)
        valid = self.hta_valid
        neg = torch.full_like(S, float("-inf"))
        Sm = torch.where(valid, S, neg).amax(-1, keepdim=True)
        Sm = torch.where(torch.isfinite(Sm), Sm, torch.zeros_like(Sm))
        e = torch.exp(torch.where(valid, (S - Sm) / float(OPTS["tau"]), neg))
        alpha = e / e.sum(-1, keepdim=True).clamp_min(1e-12)
        conf = S.amax(-1, keepdim=True)
        lwh = torch.einsum("bct,ctk->bck", alpha, self.hta_lwh)
        pos = alpha > 0       # 0·log 0 = 0，且 detach=False 时反传不出 NaN（xlogy 在 0 处梯度为 −inf·0）
        ent = -(alpha * torch.log(torch.where(pos, alpha, torch.ones_like(alpha)))).sum(-1, keepdim=True)
        Gf = torch.cat([S, conf, lwh, ent], dim=-1)                       # (B, 784, 58)
        to_map = lambda t: t.transpose(1, 2).reshape(B, t.shape[-1], bc.G_DET, bc.G_DET)
        return to_map(Gf), to_map(conf), to_map(lwh)

    def _block_drop(self, A):
        p = float(OPTS["drop_p"])
        if not self.training or p <= 0:
            return A
        if self._hta_gen is None or self._hta_gen.device != A.device:
            self._hta_gen = torch.Generator(device=A.device); self._hta_gen.manual_seed(self.hta_seed)
        B = A.shape[0]
        keep = (torch.rand((B, 1, bc.G_DET, bc.G_DET), generator=self._hta_gen, device=A.device) >= p).to(A.dtype)
        keep = keep.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        return A * keep

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit.float()), band)          # fp32；唯一的 consume
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A.to(a_logit.dtype), 2)], dim=1))   # 原 concat 融合
        with torch.autocast(device_type=x.device.type, enabled=False):
            Ad = A.detach() if OPTS["detach"] else A
            G, conf, lwh = self.template_features(self._block_drop(Ad.float()))
        feat = feat + self.hta_proj(G)
        hm = self.heatmap_head(feat) + self.hta_beta * conf
        g = torch.sigmoid(self.hta_gate(G))
        g = torch.where(self.hta_has, g, torch.zeros_like(g))               # 无有效模板的格不混入（保持 dtype）
        wh = (1 - g) * torch.sigmoid(self.wh_head(feat)) + g * torch.exp(lwh)
        if isinstance(getattr(self, "aux", None), dict):
            self.aux["hta_g"] = g.detach()
            self.aux["hta_conf"] = conf.detach()
        return hm, wh, self.offset_head(feat), a_logit


def build(arm, seed):
    return bc.paired(HTANet, seed, use_attn=True, extra_prefixes=("hta_",), fuse="concat", hta_seed=seed)   # paired() 自己占用了 seed 这个参数名


def extra_loss(model, b, arm):
    """不加损失（方案不做模板监督）；只记录门是否打开：β、平均 g、残差分支最后 BN 的 |γ| 均值。"""
    g = model.aux.get("hta_g")
    info = {"hta_beta": float(model.hta_beta.detach()),
            "hta_gmean": float(g.float().mean()) if g is not None else 0.0,
            "hta_resgamma": float(model.hta_proj[-1].weight.detach().abs().mean())}
    return torch.zeros((), device=b.img.device), info
