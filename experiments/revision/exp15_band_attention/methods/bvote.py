"""BandVote（设计提案 [10]）：注意力门控的 Hough 投票——每个像素把证据投到"它自己那个目标"的框中心，注意力图只决定谁的票算数。

结构（原方法 + 一条投票通路；按 lead notes 保留论文的 concat 融合，设计稿原本删掉它）：
  * 注意力头 attn_head（56×56 logit）和 concat 融合与 orig 逐参数相同；A = consume(sigmoid(a_logit))，同一个 A 既进 concat 融合，
    也当投票权重（推理消融 __uniform / __gt 两处一起换）。
  * 投票头 bvote_head（f3 上 conv3×3 128→64 + BN + ReLU + conv1×1 64→4，seed + 20000 初始化）：每个 56×56 源格 p
    （28 格单位的坐标 src = ((4j + 2)/8, (4i + 2)/8)）回归
      d = d_scale · v[:, :2]：到自己目标框中心的偏移（28 格单位；d_scale = 4 只是参数化，让 1440 步的 Adam 够得着 ±7 格的偏移）；
      z = sigmoid(v[:, 2:])：自己目标的 (w, h)/224。
    投票落点 c = src + d。
  * 可分离高斯 splat 到 28×28 检测格 g = (xi, yi)（σ = 1 格，不归一化：K = exp(−|c − g|²/2) = kx·ky），fp32、autocast 关闭，
    用一次 bmm 完成（确定性、对 A / d / z 可导；没有 scatter / grid_sample）：
      V = Σ_p a_p K_pg（票密度），S_z = Σ_p a_p z_p K_pg，S_c = Σ_p a_p c_p K_pg；
      wh_vote = S_z/(V + 1e−3)，off_vote = S_c/(V + 1e−3) − g，rho = V/(V + κ)，κ = softplus(k)（初值 2）。
  * 读出：hm = hm0 + β·log1p(V/4)；wh = wh0 + γ·rho·(wh_vote − wh0)；off = off0 + γ·rho·(off_vote − off0)。
    β、γ 是学出来的标量，初值 0 → 初始化时网络输出与 orig 同 seed 的同一 arm 逐位相同（数值验证见 check_noop）。
    输出转回检测头自己的 dtype（训练时 bf16，与 orig 相同；推理 fp32）。

投票监督（extra_loss，所有 arm 完全相同，只用框信息）：
  * GT 框从本批的 wh / off / weight 目标反推（与 Batch.boxes() 相同，向量化）。
  * 监督源格：格中心落在某个 GT 框（外扩 4 px）里的 56×56 格。
  * 归属：包含它的框里，框反推的伪曲线（exp6 box_curve）在 x_p 处与 y_p 竖直距离最小的那个；
    若 x_p 不在任何包含框的曲线 x 范围（|x_p − x_v| ≤ 半宽）内，取面积最小的包含框。
  * 目标 d* = owner 中心/8 − src，z* = owner (w, h)/224；L_vote = Σ_通道 L1，在监督格上取平均（与 tb.masked_l1 同一口径），权重 1。
arm：band / boxmask = 门控注意力分别用 HBAT band / 填实框监督（trainer 里 0.7 × (BCE + Dice)）；unsup = 注意力不监督，
只靠 concat 融合和投票读出学（VoteNet 式的投票权重）；none = 设计稿的 "nogate"：没有注意力头、没有融合，A ≡ 1（所有格都投票）。
推理时不用任何真值：forward(x, band=None) 只用网络自己的 A、d、z、hm0、wh0、off0。
训练日志另记 β、γ、κ、正样本格的平均 rho / V、负样本格的平均 rho、偏移误差（px / 通道；d_err_px = 所有监督格，
d_err_A_px = 按门控 A 加权），看投票通路有没有被用上、被选中的投票人投得准不准。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb

ARMS = ("band", "boxmask", "unsup", "none")
OPTS = dict(
    d_scale=4.0,      # d = d_scale · v[:, :2]（28 格单位）
    sigma=1.0,        # splat 高斯 σ（28 格的格数）
    v_unit=4.0,       # hm += β·log1p(V / v_unit)
    kappa_init=2.0,   # κ = softplus(k)，初值
    eps=1e-3,         # 投票平均的分母 V + eps
    dilate=4.0,       # 监督源格：框外扩（px）
    lam_vote=1.0,     # 投票回归损失权重
)


def _src(G, device):
    """56 格源格中心，28 格单位：(4k + 2)/8。"""
    return (torch.arange(G, device=device, dtype=torch.float32) * bc.S_ATT + bc.S_ATT / 2.0) / bc.S_DET


def splat(a, d, z, o=OPTS):
    """a (B, 1, 56, 56) 投票权重；d (B, 2, 56, 56) 偏移；z (B, 2, 56, 56) 尺寸。全部 fp32。
    返回 V (B, 1, 28, 28)、wh_vote (B, 2, 28, 28)、off_vote (B, 2, 28, 28)。"""
    B, _, G, _ = d.shape
    Gd = bc.G_DET
    src = _src(G, d.device)
    cx = src.view(1, 1, G) + d[:, 0]                       # (B, 56, 56)：列方向是 x
    cy = src.view(1, G, 1) + d[:, 1]
    g = torch.arange(Gd, device=d.device, dtype=torch.float32)
    s2 = 2.0 * o["sigma"] ** 2
    kx = torch.exp(-((cx.reshape(B, -1, 1) - g.view(1, 1, Gd)) ** 2) / s2)     # (B, P, 28)：列
    ky = torch.exp(-((cy.reshape(B, -1, 1) - g.view(1, 1, Gd)) ** 2) / s2)     # (B, P, 28)：行
    a0 = a[:, 0]
    w = torch.stack([a0, a0 * z[:, 0], a0 * z[:, 1], a0 * cx, a0 * cy], 1).reshape(B, 5, -1)   # (B, 5, P)
    lhs = (w.unsqueeze(-1) * ky.unsqueeze(1)).transpose(2, 3).reshape(B, 5 * Gd, -1)       # (B, 5·28 行, P)
    S = torch.bmm(lhs, kx).view(B, 5, Gd, Gd)                                               # (B, 5, 行, 列)
    V = S[:, :1]
    den = V + o["eps"]
    wh_vote = S[:, 1:3] / den
    gx, gy = g.view(1, 1, Gd), g.view(1, Gd, 1)
    off_vote = torch.stack([S[:, 3] / den[:, 0] - gx, S[:, 4] / den[:, 0] - gy], 1)
    return V, wh_vote, off_vote


class BVoteNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, **kw)
        torch.manual_seed(init_seed + 20000)
        self.bvote_head = nn.Sequential(nn.Conv2d(bc.F3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                        nn.Conv2d(64, 4, 1))
        self.bvote_beta = nn.Parameter(torch.zeros(()))
        self.bvote_gamma = nn.Parameter(torch.zeros(()))
        self.bvote_k = nn.Parameter(torch.tensor(math.log(math.expm1(OPTS["kappa_init"]))))
        self.aux = {}

    def kappa(self):
        return F.softplus(self.bvote_k)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit, A = None, None
        if self.use_attn:
            a_logit = self.attn_head(f3)
            A = bc.consume(self, torch.sigmoid(a_logit), band)
            feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1))
        hm0 = self.heatmap_head(feat)
        wh0 = torch.sigmoid(self.wh_head(feat))
        off0 = self.offset_head(feat)
        v = self.bvote_head(f3)
        with torch.autocast(device_type=x.device.type, enabled=False):
            v = v.float()
            d = OPTS["d_scale"] * v[:, :2]
            z = torch.sigmoid(v[:, 2:])
            a = torch.ones_like(v[:, :1]) if A is None else A.float()
            V, wh_vote, off_vote = splat(a, d, z)
            rho = V / (V + self.kappa())
            gr = self.bvote_gamma * rho
            whf, offf = wh0.float(), off0.float()
            hm = hm0.float() + self.bvote_beta * torch.log1p(V / OPTS["v_unit"])
            wh = whf + gr * (wh_vote - whf)
            off = offf + gr * (off_vote - offf)
        if self.training:
            self.aux = dict(d=d, z=z, V=V, rho=rho, a=a)
        return hm.to(hm0.dtype), wh.to(wh0.dtype), off.to(off0.dtype), a_logit


def build(arm, seed):
    return bc.paired(BVoteNet, seed, use_attn=arm != "none", extra_prefixes=("bvote_",), fuse="concat", init_seed=seed)


# ───────────────────────── 投票监督（只用框） ─────────────────────────
def target_boxes(b):
    """本批 GT 框（与 Batch.boxes() 一样从 wh / off / weight 目标反推；框中心正样本时每个目标恰好一个正样本格），一次 nonzero 向量化。
    返回 (N, 4) 输入坐标的框和 (N,) 图号。"""
    bi, ys, xs = torch.nonzero(b.weight[:, 0] > 0, as_tuple=True)
    cx = (xs.float() + b.off[bi, 0, ys, xs].float()) * bc.S_DET
    cy = (ys.float() + b.off[bi, 1, ys, xs].float()) * bc.S_DET
    w = b.wh[bi, 0, ys, xs].float() * bc.IMG
    h = b.wh[bi, 1, ys, xs].float() * bc.IMG
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), bi


def pseudo_curves(boxes):
    """exp6 box_curve 的张量版：boxes (n, 4) → x_v, y_v, s, a（= max(1, |y_v|)）、半宽 hw。"""
    x1, y1, x2, y2 = boxes.unbind(1)
    th = ((y2 - y1) / 2.0).clamp(2.0, 16.0)
    xv, yv, hw = (x1 + x2) / 2.0, y1 + th / 2.0, ((x2 - x1) / 2.0).clamp(min=1.0)
    y_edge = torch.maximum(yv + 1.0, y2 - th / 2.0)
    a = yv.abs().clamp(min=1.0)
    q = (y_edge - yv) / a + 1.0
    s = (a * torch.sqrt((q * q - 1.0).clamp(min=1e-6)) / hw).clamp(0.5, 10.0)
    return xv, yv, s, a, hw


@torch.no_grad()
def vote_targets(boxes, img_idx, B, G, o=OPTS):
    """→ d* (B, 2, G, G)（28 格单位）、z* (B, 2, G, G)、监督掩码 sup (B, G, G)。"""
    device = boxes.device
    if len(boxes) == 0:
        z = torch.zeros((B, G, G), device=device)
        return torch.zeros((B, 2, G, G), device=device), torch.zeros((B, 2, G, G), device=device), z
    pix = _src(G, device) * bc.S_DET                                                           # 源格中心（px）
    mine = (img_idx.view(1, -1) == torch.arange(B, device=device).view(-1, 1)).view(B, -1, 1, 1)
    inside = (bc.box_masks(boxes, G, bc.S_ATT, o["dilate"]).unsqueeze(0) > 0) & mine          # (B, N, G, G)
    xv, yv, s, a, hw = [t.view(1, -1, 1, 1) for t in pseudo_curves(boxes)]
    dx = pix.view(1, 1, 1, G) - xv                                                             # (1, N, 1, G)
    yc = yv + a * (torch.sqrt(1.0 + (dx * s / a) ** 2) - 1.0)
    dist = (pix.view(1, 1, G, 1) - yc).abs()                                                   # (1, N, G, G)
    span = dx.abs() <= hw
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).view(1, -1, 1, 1)
    key = torch.where(inside & span, dist, torch.where(inside, 1e6 + area, torch.full_like(dist, float("inf"))))
    own = key.argmin(1)                                                                         # (B, G, G)
    sup = inside.any(1).float()
    cxo = ((boxes[:, 0] + boxes[:, 2]) / 2.0)[own] / bc.S_DET
    cyo = ((boxes[:, 1] + boxes[:, 3]) / 2.0)[own] / bc.S_DET
    src = _src(G, device)
    dt = torch.stack([cxo - src.view(1, 1, G), cyo - src.view(1, G, 1)], 1) * sup.unsqueeze(1)
    zt = torch.stack([(boxes[:, 2] - boxes[:, 0])[own], (boxes[:, 3] - boxes[:, 1])[own]], 1) / bc.IMG * sup.unsqueeze(1)
    return dt, zt, sup


def extra_loss(model, b, arm):
    o = OPTS
    aux = model.aux
    d, z, V, rho = aux["d"], aux["z"], aux["V"], aux["rho"]
    B, _, G, _ = d.shape
    boxes, img_idx = target_boxes(b)
    dt, zt, sup = vote_targets(boxes, img_idx, B, G)
    n = sup.sum().clamp(min=1.0)
    ld = ((d - dt).abs().sum(1) * sup).sum() / n
    lz = ((z - zt).abs().sum(1) * sup).sum() / n
    loss_vote = ld + lz
    with torch.no_grad():
        pos = (b.weight > 0).float()
        npos, nneg = pos.sum().clamp(min=1.0), (1 - pos).sum().clamp(min=1.0)
        # 门控加权的偏移误差（px / 通道）：被注意力选中的投票人投得准不准（对照 d_err_px = 所有监督格的平均）
        wa = aux["a"][:, 0].detach() * sup
        d_err_a = ((d - dt).abs().sum(1) * wa).sum() / wa.sum().clamp(min=1e-6) * bc.S_DET / 2.0
        diag = torch.stack([loss_vote.detach(), ld.detach() * bc.S_DET / 2.0, d_err_a, model.bvote_beta.detach(),
                            model.bvote_gamma.detach(), model.kappa().detach(), (rho * pos).sum() / npos,
                            (rho * (1 - pos)).sum() / nneg, (V * pos).sum() / npos])
        info = dict(zip(("vote", "d_err_px", "d_err_A_px", "beta", "gamma", "kappa", "rho_pos", "rho_neg", "V_pos"), diag.tolist()))
    return o["lam_vote"] * loss_vote, info


# ───────────────────────── 自检：初始化时是不是恒等 ─────────────────────────
@torch.no_grad()
def check_noop(seed=0, n=4):
    """同 seed 的 orig 与 bvote（各 arm）在随机输入上的输出差（eval 和 train 两种 BN 模式；train 模式下在 bf16 autocast 里比）。"""
    from methods import orig
    x = torch.rand(n, 1, bc.IMG, bc.IMG, device=tb.device)
    out = {}
    for arm in ("band", "unsup", "none"):
        m0, m1 = orig.build(arm, seed), build(arm, seed)
        m0.attn_override = m1.attn_override = None
        for mode in ("eval", "train"):
            getattr(m0, mode)(); getattr(m1, mode)()
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(mode == "train" and tb.device.type == "cuda")):
                y0, y1 = m0(x), m1(x)
            out[f"{arm}/{mode}"] = max(float((p - q).abs().max()) if p is not None else 0.0 for p, q in zip(y0, y1)) \
                if all((p is None) == (q is None) and (p is None or p.dtype == q.dtype) for p, q in zip(y0, y1)) else "dtype/None mismatch"
    return out
