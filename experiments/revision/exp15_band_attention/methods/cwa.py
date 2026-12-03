"""cwa（实验 17 第 7 轮）：逐列定位注意力（column-wise attention，借鉴车道线检测 UFLD 的逐行分类 + forward attention 的前向递推）。

双曲线 y(x) 对 x 单值：对每个检测格 c，在每一列上对"曲线在哪一行"做 softmax，再给一个"曲线是否延续到这一列"的概率。
    发射项    E_c(i, j) = s · a(i, j)                          a = 全图 band 注意力头的 logit（56×56，类别级，一张图所有目标共用）
    起点      列 j0 = 框中心所在列；α_0 = softmax_i[E(i, j0) − (y_i − (回归框上沿 + δ))² / 2σ0²]
    递推      向左、向右各走 k = 1 … 55 列：
              pred_k = T_k * α_{k−1}（按行的 9 抽头转移核，可学，按 k 分 4 档；表示"往外走一列，曲线下降多少行"）
              logit_k = E(·, j0 ± k) + log pred_k ；α_k = softmax_i logit_k ；m_k = logsumexp_i logit_k
              c_k = sigmoid(w · m_k + b)（延续概率）；存在性 e_k = Π_{t ≤ k} c_t
              转移核在第 1 步之后只许 Δ ≥ 0（往外走曲线不上升：双曲线两臂单调下降的硬先验）。
    读框      左右 = 连续 c_k ≥ 0.5 的列的范围 ± m_x（补 1 列断点；曲线上的点若离别的热图峰值的框中心更近就停，即 fit 的 Voronoi 划分）；上下 = 这些列上曲线高度（α_k 在峰值 ±2 行内的期望）的最小 / 最大 − t_up / + t_dn。
    输出      最终框 = 回归框 ∪ 注意力框（与后处理 fit 选中的 union 相同）；只在 eval 时这样输出，训练时返回回归头的输出（照常训练回归头）。
全部可学参数 45 个标量（s、δ、σ0、4×9 转移核、w、b、三个边距），没有新的卷积层。检测通路 = ctxbh（上下文块 + 旁路注意力头）。

监督（band arm；extra_loss）：正样本格的目标 band = 本 arm 掩码 ∩ 自己的框（外扩 dilate）。
    每列的行分布：交叉熵（目标 = 该列 band 像素归一化）；延续概率：BCE（目标 = 该列有没有 band，到第一处没有为止）；
    三个边距：注意力框与真值框的 L1（其余量 detach）。训练时起点加高斯噪声（x 4 px、上沿 6 px），模拟测试时回归框的误差。
    OPTS["grad_map"] = False：发射项里的 a detach，注意力头只由原来的 BCE + Dice 训练（主干与旁路版相同的训练信号）；
    True（cwg）：逐列损失也回传到注意力头（按解码需要训练注意力图）。
    OPTS["content"] = True（cwq）：发射项加实例项 q_c · k(i, j) / √d（q 来自检测特征，k 来自 f3；q 零初始化）。
boxmask / boxarc arm：同一套代码，目标换成本 arm 的掩码。unsup：不做逐列监督（只有边距的 L1）。
推理消融：uniform / gt 换的是全图注意力 a（经 consume）；uniform 下发射项是常数，延续概率落到阈值以下，输出退回回归框。"""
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
OPTS = dict(grad_map=False, content=False, d=32, R=4, sigma0=3.0, delta0=1.75, t0=7.0, dilate=4.0, lam_col=1.0, lam_stop=1.0, lam_box=1.0,
            win=2, buckets=(1, 6, 14), mono=True, own=True, seed_thr=0.1, gap=1, mode="union", jit_y=6.0, jit_x=4.0)
G, P, IMG, S = 28, 56, 224, 8
CELL = IMG / P      # 4 px


class CWANet(CtxBNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        super(CtxBNet, self).__init__(use_attn=True, fuse="gate", **kw)     # attn_head 与 off_band / pbtr / ctxbh 同初始化
        self._build_ctx(init_seed)                                           # ctx_* 与 ctxb / ctxbh 同初始化
        torch.manual_seed(init_seed + 40000)
        R = OPTS["R"]
        dlt = torch.arange(-R, R + 1, dtype=torch.float32)                   # Δ = 往外走一列时曲线下降的行数
        self.cwa_kern = nn.Parameter((-(dlt - 0.5) ** 2 / (2 * 1.5 ** 2)).repeat(len(OPTS["buckets"]) + 1, 1))
        self.cwa_s = nn.Parameter(torch.tensor(1.0))
        self.cwa_seed = nn.Parameter(torch.tensor([OPTS["delta0"], math.log(OPTS["sigma0"])]))   # δ（行）、log σ0
        self.cwa_stop = nn.Parameter(torch.tensor([1.0, 0.0]))               # w、b
        self.cwa_margin = nn.Parameter(torch.tensor([0.0, OPTS["t0"], OPTS["t0"]]))   # m_x、t_up、t_dn（px）
        if OPTS["content"]:
            d = OPTS["d"]
            self.cwa_key = nn.Sequential(*_conv_gn(tb.BASE_CH * 4, d, 8))
            self.cwa_q = nn.Conv2d(tb.BASE_CH * 8, d, 1)
            nn.init.zeros_(self.cwa_q.weight); nn.init.zeros_(self.cwa_q.bias)
        self.seed, self._gen = init_seed, None
        self.off_clip = 1e3                                                   # tb.predict 不再裁 offset（这里自己裁回归的 offset）
        gi = torch.arange(G, dtype=torch.float32)
        yi, xi = torch.meshgrid(gi, gi, indexing="ij")
        self.register_buffer("cwa_xi", xi.reshape(-1), persistent=False)
        self.register_buffer("cwa_yi", yi.reshape(-1), persistent=False)
        self.register_buffer("cwa_rows", (torch.arange(P, dtype=torch.float32) + 0.5), persistent=False)   # 行中心（单位：行）

    def jitter(self, n, dev):
        """训练时给起点（回归框上沿 / 中心 x）加噪声：训练集上回归头很准，测试时没那么准。专用 generator（seed + 40000）。"""
        if self._gen is None or self._gen.device != dev:
            self._gen = torch.Generator(device=dev); self._gen.manual_seed(self.seed + 40000)
        z = torch.randn(n, 2, device=dev, generator=self._gen)
        return z[:, 0] * OPTS["jit_x"], z[:, 1] * OPTS["jit_y"]

    # ───────────────────────── 逐列递推 ─────────────────────────
    def trace(self, E, cx, ytop):
        """E (N, 56 行, 56 列) 发射项；cx (N,) 框中心 x（px）；ytop (N,) 回归框上沿（px）。全部 fp32。
        返回 dict：j0 (N,)；logit0 (N, 56)；logits (N, 2, K, 56)（方向 0 = 向左，1 = 向右）；stop (N, 2, K) 延续概率的 logit；
        valid (N, 2, K) 该列是否在图内。K = 55。"""
        N = E.shape[0]
        K = P - 1
        R = OPTS["R"]
        rows = self.cwa_rows
        j0 = (cx / CELL).floor().clamp(0, P - 1).long()
        delta, sig = self.cwa_seed[0], self.cwa_seed[1].exp()
        prior = -((rows[None] - (ytop[:, None] / CELL + delta)) ** 2) / (2 * sig ** 2)
        ar = torch.arange(N, device=E.device)
        logit0 = E[ar, :, j0] + prior                                        # (N, 56)
        kl = self.cwa_kern
        if OPTS["mono"]:                                                     # 第 1 步之后只许 Δ ≥ 0：往外走，曲线不上升（双曲线两臂单调下降）
            neg = (torch.arange(-R, R + 1, device=E.device) < 0)[None] & (torch.arange(kl.shape[0], device=E.device) > 0)[:, None]
            kl = kl.masked_fill(neg, float("-inf"))
        kern = torch.softmax(kl, dim=1).flip(1)                              # conv1d 是互相关：pred[i] = Σ_Δ T(Δ) α[i − Δ]
        bk = torch.bucketize(torch.arange(1, K + 1), torch.tensor(OPTS["buckets"]), right=False).tolist()
        w, b = self.cwa_stop[0], self.cwa_stop[1]
        ks = torch.arange(1, K + 1, device=E.device)
        logits, stops, valids = [], [], []
        for sgn in (-1, 1):
            jc = j0[:, None] + sgn * ks[None]                                # (N, K)
            valid = (jc >= 0) & (jc < P)
            cols = E[ar[:, None], :, jc.clamp(0, P - 1)]                     # (N, K, 56)
            alpha = torch.softmax(logit0, dim=1)
            lg, st = [], []
            for k in range(K):
                pred = F.conv1d(alpha[:, None], kern[bk[k]][None, None], padding=R)[:, 0]
                l = cols[:, k] + torch.log(pred + 1e-6)
                st.append(w * torch.logsumexp(l, dim=1) + b)
                alpha = torch.softmax(l, dim=1)
                lg.append(l)
            logits.append(torch.stack(lg, 1)); stops.append(torch.stack(st, 1)); valids.append(valid)
        return dict(j0=j0, logit0=logit0, logits=torch.stack(logits, 1), stop=torch.stack(stops, 1), valid=torch.stack(valids, 1))

    def readout(self, t, centers=None, seeds=None, cand=None):
        """递推结果 → 注意力框 (N, 4)（px，x1 y1 x2 y2）与每个方向延续的列数 (N, 2)。硬读出，只有边距带梯度。
        centers (M, 2)、seeds (M,) bool、cand (N,)：做 Voronoi 归属时给——曲线上的点离别的种子（热图峰值，分数 ≥ seed_thr）的框中心
        比离自己的框中心更近，就不再算自己的（与后处理 fit 的 Voronoi 划分相同）。自己 3×3 邻域内的种子不算"别的"。"""
        rows = self.cwa_rows
        win = OPTS["win"]

        def height(lg):                                                      # (..., 56) → 峰值 ±win 行内的期望（px）
            a = torch.softmax(lg, dim=-1)
            pk = a.argmax(-1, keepdim=True)
            m = ((torch.arange(P, device=lg.device) - pk).abs() <= win).float() * a
            return (m * rows).sum(-1) / m.sum(-1).clamp(min=1e-8) * CELL

        y0 = height(t["logit0"])                                             # (N,)
        yk = height(t["logits"])                                             # (N, 2, K)
        raw = (t["stop"] >= 0) & t["valid"]                                  # (N, 2, K)
        K = raw.shape[-1]
        if centers is not None and bool(seeds.any()):
            sgn = torch.tensor([-1.0, 1.0], device=yk.device)[None, :, None]
            px = (t["j0"].float()[:, None, None] + sgn * torch.arange(1, K + 1, device=yk.device)[None, None] + 0.5) * CELL
            own = centers[cand]                                              # (N, 2)
            d_own = (px - own[:, 0, None, None]) ** 2 + (yk - own[:, 1, None, None]) ** 2
            sc = centers[seeds]                                              # (Ms, 2)
            near = ((self.cwa_xi[cand][:, None] - self.cwa_xi[seeds][None]).abs() <= 1) & ((self.cwa_yi[cand][:, None] - self.cwa_yi[seeds][None]).abs() <= 1)
            d_oth = (px[..., None] - sc[:, 0]) ** 2 + (yk[..., None] - sc[:, 1]) ** 2                # (N, 2, K, Ms)
            d_oth = d_oth.masked_fill(near[:, None, None, :], float("inf")).amin(-1)
            raw = raw & (d_own <= d_oth)
        if OPTS["gap"]:                                                      # 补 1 列断点：前后两列都延续，中间这一列也算
            z = torch.zeros_like(raw[..., :1])
            raw = raw | (torch.cat([z, raw[..., :-1]], -1) & torch.cat([raw[..., 1:], z], -1))
        on = raw.float().cumprod(-1)                                         # 连续延续的列
        n = on.sum(-1)                                                       # (N, 2)
        big = 1e6
        ymin = torch.minimum(y0, torch.where(on > 0, yk, torch.full_like(yk, big)).amin(dim=(1, 2)))
        ymax = torch.maximum(y0, torch.where(on > 0, yk, torch.full_like(yk, -big)).amax(dim=(1, 2)))
        mx, tu, td = self.cwa_margin
        j0 = t["j0"].float()
        box = torch.stack([(j0 - n[:, 0]) * CELL - mx, ymin - tu, (j0 + n[:, 1] + 1) * CELL + mx, ymax + td], 1)
        return box, n

    def emission(self, a, f3, f, idx=None):
        """a (B, 56, 56) logit → 每个候选的发射项。idx = None：全部 784 格（B 必须为 1 或逐图调用）；否则 idx = (b, cell)。"""
        if not OPTS["grad_map"]:
            a = a.detach()
        if idx is None:
            E = (self.cwa_s * a)[:, None].expand(-1, G * G, -1, -1).reshape(-1, P, P)
            if OPTS["content"]:
                k = self.cwa_key(f3.float()).flatten(2)                      # (B, d, 3136)
                q = self.cwa_q(f.float()).flatten(2).transpose(1, 2)         # (B, 784, d)
                E = E + (torch.bmm(q, k) / math.sqrt(OPTS["d"])).view(-1, P, P)
            return E
        bi, ci = idx
        E = self.cwa_s * a[bi]
        if OPTS["content"]:
            k = self.cwa_key(f3.float())[bi]                                 # (N, d, 56, 56)
            q = self.cwa_q(f.float()).flatten(2)[bi, :, ci]                  # (N, d)
            E = E + torch.einsum("nd,ndhw->nhw", q, k) / math.sqrt(OPTS["d"])
        return E

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        r = self.ctx_stem(feat)
        for blk in self.ctx_blocks:
            r = r + blk(r)
        f = self.ctx_fuse(torch.cat([feat, r], dim=1))
        hm, wh, off = self.heatmap_head(f), torch.sigmoid(self.wh_head(f)), self.offset_head(f)
        a_logit = self.attn_head(f3)
        if getattr(self, "attn_override", None) is None:
            a = a_logit.float()
        else:
            Ao = bc.consume(self, torch.sigmoid(a_logit.float()), band).float().clamp(1e-4, 1 - 1e-4)
            a = torch.log(Ao) - torch.log1p(-Ao)
        if self.training:
            self.aux.update(a=a[:, 0], f3=f3, f=f, wh=wh, off=off)
            return hm, wh, off, a_logit
        B = x.shape[0]
        with torch.autocast(device_type=x.device.type, enabled=False):
            whf, oc = wh.float().flatten(2), off.float().flatten(2).clamp(-0.5, 0.5)    # (B, 2, 784)
            cx = (self.cwa_xi[None] + oc[:, 0]) * S; cy = (self.cwa_yi[None] + oc[:, 1]) * S
            w = whf[:, 0] * IMG; h = whf[:, 1] * IMG
            reg = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)      # (B, 784, 4)
            hs = torch.sigmoid(hm.float())
            seeds = ((hs == F.max_pool2d(hs, 3, 1, 1)) & (hs >= OPTS["seed_thr"])).flatten(1)   # (B, 784) 热图峰值
            E = self.emission(a[:, 0], f3, f).view(B, G * G, P, P)
            cand = torch.arange(G * G, device=x.device)
            att = []
            for i in range(B):
                t = self.trace(E[i], cx[i], cy[i] - h[i] / 2)
                ctr = torch.stack([cx[i], cy[i]], 1)
                att.append(self.readout(t, ctr, seeds[i], cand)[0] if OPTS["own"] else self.readout(t)[0])
            att = torch.stack(att)
            uni = torch.cat([torch.minimum(reg[..., :2], att[..., :2]), torch.maximum(reg[..., 2:], att[..., 2:])], -1)
            out = {"union": uni, "replace": att, "reg": reg}[OPTS["mode"]]
            out = torch.where(seeds[..., None], out, reg)                    # 分数低于 seed_thr / 不是峰值的格不改（与 fit 相同）
            self.last = dict(reg=reg, att=att, uni=uni, seeds=seeds)
            wh2 = torch.stack([(out[..., 2] - out[..., 0]) / IMG, (out[..., 3] - out[..., 1]) / IMG], 1).clamp(0, 1).view(B, 2, G, G)
            off2 = torch.stack([(out[..., 0] + out[..., 2]) / 2 / S - self.cwa_xi[None], (out[..., 1] + out[..., 3]) / 2 / S - self.cwa_yi[None]], 1).view(B, 2, G, G)
        return hm, wh2, off2, a_logit


def extra_loss(model, b, arm):
    aux = model.aux
    a = aux["a"]
    zero = torch.zeros((), device=a.device)
    bi, yi, xi = torch.nonzero(b.weight[:, 0] > 0, as_tuple=True)
    if len(bi) == 0:
        return zero, {}
    ci = yi * G + xi
    with torch.autocast(device_type=a.device.type, enabled=False):
        # 真值框（由目标反推）与起点（回归头的输出，detach；与推理一致）
        gcx = (xi.float() + b.off[bi, 0, yi, xi].float()) * S; gcy = (yi.float() + b.off[bi, 1, yi, xi].float()) * S
        gw = b.wh[bi, 0, yi, xi].float() * IMG; gh = b.wh[bi, 1, yi, xi].float() * IMG
        gt = torch.stack([gcx - gw / 2, gcy - gh / 2, gcx + gw / 2, gcy + gh / 2], 1)
        oc = aux["off"].detach().float()[bi, :, yi, xi].clamp(-0.5, 0.5)
        cx = (xi.float() + oc[:, 0]) * S; cy = (yi.float() + oc[:, 1]) * S
        h = aux["wh"].detach().float()[bi, 1, yi, xi] * IMG
        jx, jy = model.jitter(len(bi), a.device)
        t = model.trace(model.emission(a, aux["f3"], aux["f"], (bi, ci)), cx + jx, cy - h / 2 + jy)
        box, n = model.readout(t)
        l_box = F.l1_loss(box, gt) / IMG * 4.0                               # 只训练三个边距
        info = {"cwa_box": l_box.detach(), "cwa_n": n.sum(1).mean().detach()}
        if arm == "unsup":
            return OPTS["lam_box"] * l_box, info
        # 目标：本 arm 掩码 ∩ 自己的框（外扩 dilate）
        pc = model.cwa_rows * CELL
        dl = OPTS["dilate"]
        inx = (pc[None] >= gt[:, 0:1] - dl) & (pc[None] <= gt[:, 2:3] + dl)  # (N, 56) 列
        iny = (pc[None] >= gt[:, 1:2] - dl) & (pc[None] <= gt[:, 3:4] + dl)  # (N, 56) 行
        tgt = (b.band[bi, 0].float() > 0.5).float() * iny[:, :, None].float() * inx[:, None, :].float()    # (N, 56 行, 56 列)
        N, K = len(bi), P - 1
        ar = torch.arange(N, device=a.device)
        ks = torch.arange(1, K + 1, device=a.device)
        j0 = t["j0"]

        def ce(logit, col):                                                  # 列的行分布交叉熵；col (..., 56) 0/1
            m = col.sum(-1)
            q = col / m.clamp(min=1.0)[..., None]
            return -(q * torch.log_softmax(logit, -1)).sum(-1), (m > 0).float()

        c0, e0 = ce(t["logit0"], tgt[ar, :, j0])
        l_col, n_col = (c0 * e0).sum(), e0.sum()
        l_stop, n_stop = zero, zero
        for d, sgn in enumerate((-1, 1)):
            jc = j0[:, None] + sgn * ks[None]
            valid = t["valid"][:, d].float()
            cols = tgt[ar[:, None], :, jc.clamp(0, P - 1)] * valid[..., None]            # (N, K, 56)
            c, ex = ce(t["logits"][:, d], cols)                              # ex (N, K)：这一列有没有本目标的 band
            alive = torch.cat([torch.ones_like(ex[:, :1]), ex.cumprod(1)[:, :-1]], 1)   # 到第一处没有 band 为止（含那一列）
            on = alive * ex
            l_col = l_col + (c * on).sum(); n_col = n_col + on.sum()
            sm = alive * valid
            l_stop = l_stop + (F.binary_cross_entropy_with_logits(t["stop"][:, d], ex, reduction="none") * sm).sum()
            n_stop = n_stop + sm.sum()
        l_col = l_col / n_col.clamp(min=1.0); l_stop = l_stop / n_stop.clamp(min=1.0)
        info.update(cwa_col=l_col.detach(), cwa_stop=l_stop.detach())
    return OPTS["lam_col"] * l_col + OPTS["lam_stop"] * l_stop + OPTS["lam_box"] * l_box, info


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(CWANet, seed, use_attn=True, extra_prefixes=("ctx_", "cwa_"), init_seed=seed)
