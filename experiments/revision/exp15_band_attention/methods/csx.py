"""csx：HBAT 曲线支持专家（设计 P1，按评审建议并入 ArcCheck 的 9 个尺寸假设）。

原网络不变（主干、band 监督的注意力头 attn_head、论文原 1 通道 concat 融合、三个检测头）。在它上面加一个只看图的读取器：
  1. 每个 28×28 格用自己（detach 的）wh / offset 解出一个框，再围绕同一中心取 9 个尺寸假设 w×{0.8, 1, 1.25} × h×{0.8, 1, 1.25}；
  2. 每个假设按 exp0 / exp6 的 box_curve 伪曲线（地表 = 图顶，a = y_v，顶点在框顶中心下 th/2，翼端在框底角上 th/2，
     th = clamp(h/2, 2, 16)）给出 17 个点 u ∈ [−1.25, 1.25]，再上下各错开 0.75·th 两行（横穿 ribbon 的剖面），共 51 个点；
  3. 在预测的注意力图 A = sigmoid(a_logit)（56×56，原值，不池化）上用 gather 双线性取样（不用 grid_sample；反向自己写：排序 + float64 前缀和求段和，确定性且快），
     加 17 个图内标志 → 68 维，送进一个只看这些样本、不看任何图像特征的小 MLP g（68→32→32→1，最后一层零初始化），得到每个假设的拟合分 q；
  4. π = softmax_h(q)：分数 s = Σ π q 加到热图 logit 上（专家乘积），尺寸 wh = wh_img · exp(Σ π log α)（软选尺寸假设）。
零初始化时 q ≡ 0、π 均匀、Σ π log α = 0，网络输出与 orig 的 band arm 逐位相同。

额外损失（extra_loss，固定 0.5 权重）：
  (b) s 单独的 focal（所有格），让图专家必须自己会检测、不能塌成 0；
  (c) 特权 teacher forcing：同一个 g 在同样的点上读本 arm 的真实掩码（band arm = 真实 band，boxmask arm = 真实框），
      得到 s_gt，也加 focal（只在训练、只在 band / boxmask arm；unsup arm 没有任何掩码）；
  (d) 峰值周围 3×3 邻格（不含峰值格本身）的 wh_img / offset L1，让邻格的框假设也有意义。
注意力图的两处使用（concat 融合、曲线读取）都经过 bc.consume，推理消融同时替换两处。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
import train_pos as tp

ARMS = ("band", "boxmask", "unsup")
OPTS = dict(
    n_u=17,          # 每条曲线上的点数
    u_max=1.25,      # u ∈ [−u_max, u_max]（|u| > 1 落在翼端之外）
    row=0.75,        # 上下两行的错开量（× th）
    hyp=1.25,        # 尺寸假设：w、h 各乘 {1/hyp, 1, hyp}
    th_min=2.0, th_max=16.0,   # box_curve 的 th = clamp(h/2, th_min, th_max)（输入像素）
    hidden=32,
    w_aux=0.5,       # s 单独的 focal
    w_gt=0.5,        # 真实掩码 teacher forcing 的 focal
    w_dense=0.5,     # 3×3 邻格的 wh / offset L1
)


@torch.no_grad()
def bilinear_taps(px, py, H=bc.G_ATT, W=bc.G_ATT, stride=bc.S_ATT):
    """输入像素坐标 px, py (B, K)（detach）→ 双线性的 4 个取样格 idx (B, 4K)、权重 wts (B, 4K)（图外权重为 0）、
    左上取样格在补边网格 (H+1)×(W+1) 上的编号 key (B, K)（反向用）。
    与 exp6 train_read.sample_points 相同的约定（像素 p ↔ 图格 p / stride − 0.5）；预测图和真实掩码共用一套。"""
    B = px.shape[0]
    u, v = px / stride - 0.5, py / stride - 0.5
    u0, v0 = torch.floor(u), torch.floor(v)
    tu, tv = (u - u0).unsqueeze(-1), (v - v0).unsqueeze(-1)
    du = torch.tensor([0.0, 0.0, 1.0, 1.0], device=px.device)
    dv = torch.tensor([0.0, 1.0, 0.0, 1.0], device=px.device)
    ui, vi = u0.unsqueeze(-1) + du, v0.unsqueeze(-1) + dv                        # (B, K, 4)
    wts = (du * tu + (1 - du) * (1 - tu)) * (dv * tv + (1 - dv) * (1 - tv))
    wts = wts * ((ui >= 0) & (ui < W) & (vi >= 0) & (vi < H))
    idx = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1)).long()
    key = ((v0.clamp(-1, H - 1) + 1) * (W + 1) + u0.clamp(-1, W - 1) + 1).long()   # 越界的点 4 个权重都是 0，key 取哪都行
    return idx.reshape(B, -1), wts.reshape(B, -1), key


class _Sample(torch.autograd.Function):
    """前向 gather；反向不用 gather 自带的反向（确定性模式下走 index_put 累加，样本 ~1e7、重复很多时很慢），
    改成按左上取样格排序 + float64 前缀和求段和（确定性），再把 4 个取样格错位相加。"""

    @staticmethod
    def forward(ctx, flat, idx, wts, key, H, W):
        B = flat.shape[0]
        ctx.save_for_backward(wts, key)
        ctx.shape = (B, H, W)
        return (torch.gather(flat, 1, idx) * wts).view(B, -1, 4).sum(-1)

    @staticmethod
    def backward(ctx, g):
        wts, key = ctx.saved_tensors
        B, H, W = ctx.shape
        n = (H + 1) * (W + 1)
        gv = (g.unsqueeze(-1) * wts.view(B, -1, 4)).reshape(-1, 4)                     # (B·K, 4)
        k = (key + torch.arange(B, device=key.device).view(B, 1) * n).reshape(-1)
        ks, perm = torch.sort(k, stable=True)
        vals = gv[perm].double().t().contiguous()                                       # (4, M)
        M = vals.shape[1]
        cs = torch.cat([vals.new_zeros(1), torch.cumsum(vals.reshape(-1), 0)])         # 一维前缀和（二维按行扫描慢 20 倍）
        ends = torch.searchsorted(ks, torch.arange(B * n, device=k.device), right=True)
        starts = torch.cat([ends.new_zeros(1), ends[:-1]])
        row = (torch.arange(4, device=k.device) * M).view(4, 1)
        seg = (cs[row + ends] - cs[row + starts]).float().t().reshape(B, H + 1, W + 1, 4)
        # 左上取样格 (v0, u0) 在补边网格上是 (v0+1, u0+1)；4 个取样格 (du, dv) = (0,0) (0,1) (1,0) (1,1)
        gm = seg[:, 1:, 1:, 0] + seg[:, :-1, 1:, 1] + seg[:, 1:, :-1, 2] + seg[:, :-1, :-1, 3]
        return gm.reshape(B, H * W), None, None, None, None, None


def sample_map(m, idx, wts, key):
    """m (B, 1, H, W) → (B, K)：gather 双线性取样（不用 F.grid_sample：它的反向在确定性模式下没有 CUDA 实现）。"""
    B, _, H, W = m.shape
    return _Sample.apply(m.reshape(B, H * W), idx, wts, key, H, W)


class CSXNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=True, fuse="concat", init_seed=0):
        super().__init__(use_attn=use_attn, fuse=fuse)
        o = OPTS
        torch.manual_seed(init_seed + 20000)
        h = int(o["hidden"])
        self.n_u = int(o["n_u"])
        self.csx_g = nn.Sequential(nn.Linear(4 * self.n_u, h), nn.ReLU(inplace=True), nn.Linear(h, h), nn.ReLU(inplace=True),
                                   nn.Linear(h, 1))
        nn.init.zeros_(self.csx_g[-1].weight)
        nn.init.zeros_(self.csx_g[-1].bias)
        c = math.log(float(o["hyp"]))
        la = torch.tensor([[i * c, j * c] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=torch.float32)   # (9, 2)：log αw, log αh
        self.register_buffer("csx_logalpha", la, persistent=False)
        self.register_buffer("csx_u", torch.linspace(-float(o["u_max"]), float(o["u_max"]), self.n_u), persistent=False)
        self.register_buffer("csx_rows", torch.tensor([-float(o["row"]), 0.0, float(o["row"])]), persistent=False)
        self.aux = {}
        self.csx_off = False          # 诊断：True = 读取器关掉（s = 0、尺寸不修正）
        self.consume_where = "both"   # 诊断：推理消融只替换 "fuse" / "reader" / "both" 处的注意力图

    # ── 几何：每格 9 个尺寸假设 × 17 个曲线点 × 3 行 ──
    @torch.no_grad()
    def curve_points(self, wh_img, off):
        """wh_img (B, 2, G, G)、off (B, 2, G, G)（已 detach、fp32）→ 取样 taps = (idx, wts, key)（G·G·9·17·3 个点）、valid (B, G·G, 9, 17)。"""
        B, _, G, _ = wh_img.shape
        o = OPTS
        ar = torch.arange(G, device=wh_img.device, dtype=torch.float32)
        ox, oy = off[:, 0].clamp(-0.5, 0.5), off[:, 1].clamp(-0.5, 0.5)
        cx = ((ar.view(1, 1, G) + ox) * bc.S_DET).reshape(B, -1, 1)           # (B, N, 1)
        cy = ((ar.view(1, G, 1) + oy) * bc.S_DET).reshape(B, -1, 1)
        w = (wh_img[:, 0] * bc.IMG).reshape(B, -1, 1) * torch.exp(self.csx_logalpha[:, 0])   # (B, N, 9)
        h = (wh_img[:, 1] * bc.IMG).reshape(B, -1, 1) * torch.exp(self.csx_logalpha[:, 1])
        # exp6 train_read.box_curve（= exp0 box_to_curve）的向量化版本
        th = (h / 2).clamp(float(o["th_min"]), float(o["th_max"]))
        yv = cy - h / 2 + th / 2
        half = (w / 2).clamp(min=1.0)
        ye = torch.maximum(yv + 1.0, cy + h / 2 - th / 2)
        a = yv.abs().clamp(min=1.0)
        q = (ye - yv) / a + 1.0
        s = (a * (q * q - 1.0).clamp(min=1e-6).sqrt() / half).clamp(0.5, 10.0)
        c2 = (s * half / a) ** 2
        u = self.csx_u
        x = cx.unsqueeze(-1) + half.unsqueeze(-1) * u                                   # (B, N, 9, P)
        y = yv.unsqueeze(-1) + a.unsqueeze(-1) * (torch.sqrt(1.0 + c2.unsqueeze(-1) * u * u) - 1.0)
        valid = ((x >= 0) & (x < bc.IMG) & (y >= 0) & (y < bc.IMG)).float()
        dy = th.unsqueeze(-1).unsqueeze(-1) * self.csx_rows                             # (B, N, 9, 1, 3)
        px = x.unsqueeze(-1).expand(*x.shape, 3)
        py = y.unsqueeze(-1) + dy
        return bilinear_taps(px.reshape(B, -1), py.reshape(B, -1)), valid

    def read(self, m, taps, valid):
        """只看图的专家：m (B, 1, 56, 56) → 分数 s (B, N)、log 尺寸修正 (B, N, 2)。fp32。"""
        B, N, Hh, P = valid.shape
        v = sample_map(m.float(), *taps).view(B, N, Hh, P * 3)
        q = self.csx_g(torch.cat([v, valid], dim=-1)).squeeze(-1)                     # (B, N, 9)
        pi = torch.softmax(q, dim=-1)
        s = (pi * q).sum(-1)
        logc = (pi.unsqueeze(-1) * self.csx_logalpha).sum(-2)                         # (B, N, 2)（不用 matmul：避开 TF32）
        return s, logc

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = torch.sigmoid(a_logit)
        Ac = bc.consume(self, A, band)
        A_fuse = Ac if self.consume_where in ("both", "fuse") else A
        A_read = Ac if self.consume_where in ("both", "reader") else A
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A_fuse, 2)], dim=1))
        hm_img, off = self.heatmap_head(feat), self.offset_head(feat)
        wh_img = torch.sigmoid(self.wh_head(feat))
        if self.csx_off:
            return hm_img, wh_img, off, a_logit
        B, _, G, _ = hm_img.shape
        with torch.autocast(device_type=hm_img.device.type, enabled=False):
            taps, valid = self.curve_points(wh_img.detach().float(), off.detach().float())
            s, logc = self.read(A_read.float(), taps, valid)
            s = s.view(B, 1, G, G)
            logc = logc.permute(0, 2, 1).reshape(B, 2, G, G)
            hm = hm_img.float() + s
            wh = (wh_img.float() * torch.exp(logc)).clamp(max=1.0)
        if self.training:
            self.aux.update(taps=taps, valid=valid, s=s, wh_img=wh_img.float(), off=off.float())
        return hm, wh, off, a_logit


def dense_l1(wh_img, off, wh_t, off_t, weight):
    """峰值格 3×3 邻格（不含峰值格本身、不含别的峰值格）：wh 目标 = 峰值的 wh，offset 目标 = 指回峰值中心。
    目标用 unfold 一次取出 9 个错位（只对目标做，不需要反向）。"""
    B, _, G, _ = weight.shape
    with torch.no_grad():
        pk = (weight > 0).float()
        unf = lambda t: F.unfold(F.pad(t, (1, 1, 1, 1)), 3).view(B, t.shape[1], 9, G, G)   # 第 k 个 = 格 (i + ky − 1, j + kx − 1)
        k = torch.arange(9, device=weight.device)
        d = torch.stack([k % 3 - 1, k // 3 - 1]).to(off.dtype).view(1, 2, 9, 1, 1)         # (kx − 1, ky − 1)
        m = unf(pk)[:, 0] * (1.0 - pk)                                                      # (B, 9, G, G)
        m[:, 4] = 0.0
        t_wh = unf(wh_t)
        t_off = unf(off_t) + d                                                              # 峰值中心 − 邻格 = off_t + (kx − 1, ky − 1)
    err = (wh_img.unsqueeze(2) - t_wh).abs().sum(1) + (off.unsqueeze(2) - t_off).abs().sum(1)
    return (err * m).sum() / m.sum().clamp(min=1.0)


def extra_loss(model, b, arm):
    o, aux = OPTS, model.aux
    hm_t, weight = b.hm.float(), b.weight.float()
    l_s = tp.focal_weighted(aux["s"], hm_t, weight)
    loss = float(o["w_aux"]) * l_s
    info = {"aux_s": l_s.detach()}
    if arm in ("band", "boxmask"):           # unsup：没有任何掩码，这一项不存在
        s_gt, _ = model.read(b.band.float(), aux["taps"], aux["valid"])
        l_gt = tp.focal_weighted(s_gt.view_as(aux["s"]), hm_t, weight)
        loss = loss + float(o["w_gt"]) * l_gt
        info["aux_gt"] = l_gt.detach()
    l_d = dense_l1(aux["wh_img"], aux["off"], b.wh.float(), b.off.float(), weight)
    loss = loss + float(o["w_dense"]) * l_d
    info["dense"] = l_d.detach()
    return loss, info


def build(arm, seed):
    assert arm in ARMS
    return bc.paired(CSXNet, seed, use_attn=True, extra_prefixes=("csx_",), fuse="concat", init_seed=seed)
