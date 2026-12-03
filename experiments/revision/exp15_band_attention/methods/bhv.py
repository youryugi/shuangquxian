"""M2 BHV：band Hough voting（解析双曲线投票到顶点）。设计见 exp15 设计稿 proposals[1]。

结构（原方法 + 一条投票通路）：
  * 注意力头（attn_head，56×56 logit）和论文的 concat 融合原样保留；A = consume(sigmoid(a_logit))，同一个 A 既进 concat
    融合，也当投票权重（推理消融 __uniform / __gt 两处一起换）。
  * 投票头 bhv_head（f3 上 conv3×3 128→64 + BN + ReLU + conv1×1 64→2，seed + 20000 初始化，最后一层 bias = (0, ln 2)）：
    每个 56×56 像素 p（像素坐标 x_p = 4j + 2, y_p = 4i + 2）回归 u = 112·tanh(r_u)（顶点到本像素的水平偏移，px）和
    s = exp(clamp(r_s, ln 0.4, ln 12))（HBAT 斜率）。
  * 解析投票（HBAT 曲线 y² = y_v² + s²u²，a = y_v）：apex_x = x_p − u，apex_y = sqrt(max(y_p² − s²u², 1))；
    软有效性 v_p = sigmoid((y_p² − s²u² − 16) / 16)；投票权重 w_p = A_p · v_p（A 是唯一学出来的投票人权重）。
  * 可分离高斯 splat 到 56×56 顶点网格（σ = 1 格 = 4 px，按格归一化，每票总质量 ≈ 1）：
    H = einsum('bpi,bpj->bij', w·ky, kx)，用 bmm 实现（确定性、对 A / u / s 可导），fp32。
  * 读出（决策格 = 28×28 中心格）：本格自己的回归框（wh / off detach，off 裁到 ±0.5，与 tb.predict 相同）给出
    顶点估计 a_c = (cx, y1 + clamp(h/4, 1, 8))（与 exp6 box_curve 的 y_v = y1 + th/2 一致）。
      V_c = 落在 a_c 周围 ±tol（8 px）窗口里的票数（H 的窗口和，窗口边缘 4 px 线性过渡）；
      M_c = 本格预测框（外扩 4 px）里的投票人总量 Σ w_p；
      P_c = V_c / (M_c + m0)，m0 = 4（先验投票人数，防止极少投票人时比值乱跳）。
    hm_out = h_local + log(P_c + 0.05)，固定权重；框（wh / off）不变。

读出的改动（相对设计稿的 S = V / (V + κ)）：所有评审都指出 S = V/(V+4) 会饱和——一个目标在 56×56 上有约 90–100 个 band
像素，部分 band 也给 S ≈ 0.9；box-mask 的投票人是 band 像素的超集，同样饱和，于是 S 在两个 arm 里都退化成"有没有东西"。
这里换成"峰度比"（vote precision）P_c = 顶点窗口里的票数 / 框里的投票人数：
  - 不饱和、与尺度无关（比值，不需要按数据集定 κ）；
  - band 图的投票人基本都在曲线上，票集中到顶点 → P 高；填实的框把 U 形内部（票落在顶点下方）和翼上方（票落在顶点上方或无效）
    的像素也算作投票人 → 分母变大、票分散 → P 低："实心框的分散投票得分低于尖锐的顶点峰"；
  - 对 unsup：把 A 到处抬高不再免费（框里不投本顶点的投票人会拉低正样本格的 P）。
因为 P 需要"票数"而不是峰高，V_c 用窗口和（等价于设计稿 ±8 px 的容差），不再用 maxpool5×5 后双线性取样。

投票监督（所有 arm 相同，只用检测框标签）：落在至少一个 GT 框里的 56×56 像素，归给伪曲线（box_curve）在 x_p 处竖直距离
最近的那个框；目标 u* = x_p − x_v*，ln s* = ln s_pseudo；损失 smooth-L1(u/32 − u*/32) + smooth-L1(r_s − ln s*)（直接监督未裁剪的
r_s，避免裁剪后梯度为 0 卡死），对监督像素取平均，权重 0.5。

arm：band / boxmask = 注意力分别用 HBAT band / 填实框监督（训练脚本里的 0.7 × (BCE + Dice)）；unsup = 注意力不监督，
A 只靠 concat 融合和投票读出学；none = 无注意力头的"全像素投票"版（w_p = v_p），用来区分"投票有用"和"band 选出的投票人有用"。
推理时不用任何真值：forward(x, band=None) 只用网络自己的 A、u、s、wh、off。
初始化不是恒等（固定的 log(P + 0.05) 先验从第一步就起作用，设计稿如此）；主干、三个检测头、注意力头和融合层与 orig 逐参数相同。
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
    u_max=112.0,      # |u| 上限（px）
    s_min=0.4, s_max=12.0,
    s_init=2.0,       # 投票头最后一层 bias：(0, ln s_init)
    v_off=16.0, v_scale=16.0,   # 有效性 sigmoid((y² − s²u² − v_off) / v_scale)（px²）
    sigma=1.0,        # splat 高斯 σ（56 格的格数）
    tol=8.0,          # 顶点窗口半宽（px）
    ramp=4.0,         # 窗口边缘线性过渡宽度（px）
    box_dilate=4.0,   # 分母 M_c 的框外扩（px）
    m0=4.0,           # 分母的先验投票人数
    eps=0.05,         # hm_out = h + log(P + eps)
    lam_vote=0.5,     # 投票回归损失权重
    u_unit=32.0,      # u 损失的单位（px）
)


def _grid(n, stride, device):
    """56 格的像素中心 4k + 2。"""
    return torch.arange(n, device=device, dtype=torch.float32) * stride + stride / 2.0


def _window(g, center, half, ramp):
    """一维软窗口：g (G,) 像素坐标，center / half (B, N) → (B, N, G)；|g − c| ≤ half − ramp/2 处为 1，≥ half + ramp/2 处为 0。"""
    d = (g.view(1, 1, -1) - center.unsqueeze(-1)).abs()
    return ((half.unsqueeze(-1) + ramp / 2.0 - d) / ramp).clamp(0.0, 1.0)


def cast_votes(A, r, o=OPTS):
    """A (B, 1, 56, 56) ∈ [0, 1] 或 None（none arm：全像素投票）；r (B, 2, 56, 56) 投票头原始输出。全部 fp32。
    返回 H (B, 56, 56) 顶点票图、w (B, 56, 56) 投票人权重、以及 u / s / 顶点坐标（诊断用）。"""
    B, _, G, _ = r.shape
    g = _grid(G, bc.S_ATT, r.device)
    yp, xp = g.view(1, G, 1), g.view(1, 1, G)
    u = o["u_max"] * torch.tanh(r[:, 0])
    s = torch.exp(r[:, 1].clamp(math.log(o["s_min"]), math.log(o["s_max"])))
    q = yp * yp - (s * u) ** 2
    valid = torch.sigmoid((q - o["v_off"]) / o["v_scale"])
    ax = xp - u
    ay = torch.sqrt(q.clamp(min=1.0))
    w = valid if A is None else A[:, 0].float() * valid
    sig = o["sigma"] * bc.S_ATT
    norm = 1.0 / (o["sigma"] * math.sqrt(2.0 * math.pi))
    kx = torch.exp(-0.5 * ((ax.reshape(B, -1, 1) - g.view(1, 1, G)) / sig) ** 2) * norm    # (B, P, 56)：列
    ky = torch.exp(-0.5 * ((ay.reshape(B, -1, 1) - g.view(1, 1, G)) / sig) ** 2) * norm    # (B, P, 56)：行
    H = torch.bmm((w.reshape(B, -1, 1) * ky).transpose(1, 2), kx)                         # (B, 56 行, 56 列)
    return H, w, dict(u=u, s=s, ax=ax, ay=ay, valid=valid)


def decision_boxes(wh, off):
    """28×28 决策格的预测框（与 tb.predict 相同：off 裁到 ±0.5，中心 = (格 + off)·8），(B, 784) 的 cx, cy, w, h。"""
    B, _, Gd, _ = wh.shape
    idx = torch.arange(Gd, device=wh.device, dtype=torch.float32)
    cx = (idx.view(1, 1, Gd) + off[:, 0].clamp(-0.5, 0.5)) * bc.S_DET
    cy = (idx.view(1, Gd, 1) + off[:, 1].clamp(-0.5, 0.5)) * bc.S_DET
    bw, bh = wh[:, 0] * bc.IMG, wh[:, 1] * bc.IMG
    return [t.reshape(B, -1) for t in (cx, cy, bw, bh)]


def readout(H, w, wh, off, o=OPTS):
    """峰度比 P_c = V_c / (M_c + m0)，(B, 1, 28, 28)。wh / off 必须已 detach。"""
    B, _, Gd, _ = wh.shape
    G = H.shape[-1]
    g = _grid(G, bc.S_ATT, H.device)
    cx, cy, bw, bh = decision_boxes(wh, off)
    apx, apy = cx, cy - bh / 2.0 + (bh / 4.0).clamp(1.0, 8.0)
    tol = torch.full_like(cx, o["tol"])
    wx, wy = _window(g, apx, tol, o["ramp"]), _window(g, apy, tol, o["ramp"])                 # (B, 784, 56)
    V = (torch.bmm(wy, H) * wx).sum(-1)
    bx = _window(g, cx, bw / 2.0 + o["box_dilate"], o["ramp"])
    by = _window(g, cy, bh / 2.0 + o["box_dilate"], o["ramp"])
    M = (torch.bmm(by, w) * bx).sum(-1)
    P = V / (M + o["m0"])
    return P.view(B, 1, Gd, Gd), V.view(B, 1, Gd, Gd), M.view(B, 1, Gd, Gd)


class BHVNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, **kw)
        torch.manual_seed(init_seed + 20000)
        self.bhv_head = nn.Sequential(nn.Conv2d(bc.F3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                      nn.Conv2d(64, 2, 1))
        with torch.no_grad():
            self.bhv_head[-1].bias.copy_(torch.tensor([0.0, math.log(OPTS["s_init"])]))
        self.aux = {}

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit, A = None, None
        if self.use_attn:
            a_logit = self.attn_head(f3)
            A = bc.consume(self, torch.sigmoid(a_logit), band)
            feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1))
        h = self.heatmap_head(feat)
        wh = torch.sigmoid(self.wh_head(feat))
        off = self.offset_head(feat)
        r = self.bhv_head(f3)
        with torch.autocast(device_type=x.device.type, enabled=False):
            r = r.float()
            H, w, geo = cast_votes(None if A is None else A.float(), r)
            P, V, M = readout(H, w, wh.detach().float(), off.detach().float())
            hm = h.float() + torch.log(P + OPTS["eps"])
        self.aux = dict(r=r, H=H, P=P, V=V, M=M, **geo)
        return hm, wh, off, a_logit


def build(arm, seed):
    return bc.paired(BHVNet, seed, use_attn=arm != "none", extra_prefixes=("bhv_",), fuse="concat", init_seed=seed)


# ───────────────────────── 投票监督 ─────────────────────────
def pseudo_curves(boxes):
    """exp6 box_curve 的张量版：boxes (n, 4) → x_v, y_v, s, a（a = max(1, |y_v|)）。"""
    x1, y1, x2, y2 = boxes.unbind(1)
    th = ((y2 - y1) / 2.0).clamp(2.0, 16.0)
    xv, yv, hw = (x1 + x2) / 2.0, y1 + th / 2.0, ((x2 - x1) / 2.0).clamp(min=1.0)
    y_edge = torch.maximum(yv + 1.0, y2 - th / 2.0)
    a = yv.abs().clamp(min=1.0)
    q = (y_edge - yv) / a + 1.0
    s = (a * torch.sqrt((q * q - 1.0).clamp(min=1e-6)) / hw).clamp(0.5, 10.0)
    return xv, yv, s, a


def target_boxes(b):
    """本批的 GT 框（与 Batch.boxes() 同样从 wh / off / weight 目标反推，框中心正样本时每个目标恰好一个正样本格），
    一次 nonzero 向量化完成（Batch.boxes() 逐图循环 + unique，在共享 GPU 上很慢）。返回 (N, 4) 框和 (N,) 图号。"""
    bi, ys, xs = torch.nonzero(b.weight[:, 0] > 0, as_tuple=True)
    cx = (xs.float() + b.off[bi, 0, ys, xs].float()) * bc.S_DET
    cy = (ys.float() + b.off[bi, 1, ys, xs].float()) * bc.S_DET
    w = b.wh[bi, 0, ys, xs].float() * bc.IMG
    h = b.wh[bi, 1, ys, xs].float() * bc.IMG
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), bi


def vote_targets(boxes, img_idx, B, G):
    """框内像素的归属（同一张图里伪曲线在 x_p 处竖直距离最近的框）→ u*、ln s*、监督掩码，各 (B, G, G)；
    另返回每张图的伪顶点附近 ±1 格的并集 (B, G, G)（诊断 vote precision 用）。"""
    device = boxes.device
    g = _grid(G, bc.S_ATT, device)
    if len(boxes) == 0:
        z = torch.zeros((B, G, G), device=device)
        return z, z, z, z
    xv, yv, s, a = [t.view(1, -1, 1, 1) for t in pseudo_curves(boxes)]
    mine = (img_idx.view(1, -1) == torch.arange(B, device=device).view(-1, 1)).view(B, -1, 1, 1)   # (B, N, 1, 1)
    inside = bc.box_masks(boxes, G, bc.S_ATT).unsqueeze(0) * mine                                   # (B, N, G, G)
    dx = g.view(1, 1, 1, G) - xv
    yc = yv + a * (torch.sqrt(1.0 + (dx * s / a) ** 2) - 1.0)
    dist = torch.where(inside > 0, (g.view(1, 1, G, 1) - yc).abs(), torch.full_like(inside, float("inf")))
    own = dist.argmin(1, keepdim=True)                                                              # (B, 1, G, G)
    sup = (inside.amax(1) > 0).float()
    ut = torch.gather(dx.expand(B, -1, G, G), 1, own)[:, 0] * sup                                  # x_p − x_v(owner)
    lst = torch.gather(torch.log(s).expand(B, -1, G, G), 1, own)[:, 0] * sup
    nx = ((g.view(1, 1, 1, G) - xv).abs() <= bc.S_ATT + 1e-3)
    ny = ((g.view(1, 1, G, 1) - yv).abs() <= bc.S_ATT + 1e-3)
    near = ((nx & ny) & mine).float().amax(1)
    return ut, lst, sup, near


def extra_loss(model, b, arm):
    o = OPTS
    aux = model.aux
    r, H, P = aux["r"], aux["H"], aux["P"]
    B, _, G, _ = r.shape
    with torch.no_grad():
        boxes, img_idx = target_boxes(b)
        ut, lst, sup, near = vote_targets(boxes, img_idx, B, G)
    n = sup.sum().clamp(min=1.0)
    lu = F.smooth_l1_loss(o["u_max"] * torch.tanh(r[:, 0]) / o["u_unit"], ut / o["u_unit"], reduction="none")
    ls = F.smooth_l1_loss(r[:, 1], lst, reduction="none")
    loss_vote = ((lu + ls) * sup).sum() / n
    with torch.no_grad():
        # 诊断：票图总质量里落在 GT 伪顶点 ±1 格以内的比例（vote precision），以及正 / 负样本格的平均 P；一次同步取回
        pos = (b.weight > 0).float()
        diag = torch.stack([loss_vote.detach(), (H * near).sum() / H.sum().clamp(min=1e-6),
                            (P * pos).sum() / pos.sum().clamp(min=1.0), (P * (1 - pos)).sum() / (1 - pos).sum().clamp(min=1.0)])
        info = dict(zip(("vote", "vote_prec", "P_pos", "P_neg"), diag.tolist()))
    return o["lam_vote"] * loss_vote, info
