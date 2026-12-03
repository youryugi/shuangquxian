"""P2（设计提案 [4]）：特权 band 教师 + 共享的读图器 + 检测感知蒸馏（detector-perceptual KD）。

结构：注意力头（attn_head，56×56 logit，与 orig 同初始化）不变；1 通道池化 concat 换成一个只看图的读图器 R
（56×56 图 → 28×28×32，三层空洞残差，感受野约 250 px），R 的输出与 bottleneck 拼接后过 pbt_fuse（1×1，288 → 256）
再进三个检测头。readout(feat, m) = 检测头(pbt_fuse(cat[feat, R(m)]))。

每一步（trainer 的学生前向之外，extra_loss 里再跑 readout 几次，主干只算一次）：
  (S) 学生：m_s = sigmoid(a_logit)（经 consume），常规检测损失 + 0.7·BCE+Dice（trainer 做）——训练全部参数。
  (T) 教师：m_t = corrupt(本 arm 的真实掩码, m_s.detach())，feat.detach()；检测损失只训练 R / pbt_fuse / 检测头，不碰主干。
  (G) 干净真实掩码过 readout（no_grad），作为蒸馏目标。
  (K) 学生图（detach 后重新设为叶子）过 readout，KD = Σ|p_k − p_g|·BCE(p_k, p_g) / max(1, n_pos) + wh 的 L1（真值中心格）；
      对 m_k 求梯度 g_k，再加代理项 λ_kd·Σ m_s·g_k —— KD 的梯度只进注意力头（和 f3 以下的主干），readout 参数不动。
  T / G / K 三个附加前向期间 BN 的 momentum 设为 0：running stats 只来自学生前向。
arm：band / boxmask 的教师输入和蒸馏目标就是 trainer 给的掩码（band / 填实的框）；
unsup 的掩码全 0：教师前向照跑（图里只有学生自己的图或空图，不含任何掩码信息，用来对齐计算量和读出头的额外训练），不做 KD。
推理：forward(x, band=None) 只走学生通路，不用任何真值。"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
import train_pos as tp

ARMS = ("band", "boxmask", "unsup", "boxarc")

OPTS = dict(
    lam_t=1.0,            # 教师前向检测损失的权重
    lam_kd=1.0,           # KD 代理项的权重
    kd_wh=1.0,            # KD 里 wh L1 的权重
    thick=1,              # 厚度扰动：max / min-pool 3×3 各一次（−1 / 0 / +1 等概率）
    max_stripes=2,        # 每张图 0..2 条被清零的竖条
    stripe_w=[2, 6],      # 竖条宽度（56 格，含两端）
    shift=1,              # 平移 ±1 格（x、y 各自 −1 / 0 / +1）
    amp_lo=0.6,           # 幅度 × U(amp_lo, 1)，之后 3×3 模糊
    p_clutter=0.5,        # 以此概率并入学生自己在（膨胀后的）真值外的假 band：max(m, m_s·(1 − maxpool5(GT)))
    teacher=True,         # 归因开关（R-plain = teacher=False, kd=False）；正式 run 用默认值
    kd=True,
    unsup_teacher=True,   # unsup arm 也跑教师前向（全 0 掩码，教师无信息）；unsup 永远不做 KD
)

_BLUR = torch.tensor([1.0, 2.0, 1.0])


def _conv_gn(cin, cout, groups, stride=1, dil=1):
    return [nn.Conv2d(cin, cout, 3, stride=stride, padding=dil, dilation=dil, bias=False), nn.GroupNorm(groups, cout),
            nn.ReLU(inplace=True)]


class MapReader(nn.Module):
    """只看注意力图的读图器：(B,1,56,56) → (B,32,28,28)。GroupNorm，没有 running stats。"""

    def __init__(self, ch=32, dils=(2, 4, 8)):
        super().__init__()
        self.stem = nn.Sequential(*_conv_gn(1, 16, 4), *_conv_gn(16, ch, 8, stride=2))
        self.blocks = nn.ModuleList([nn.Sequential(*_conv_gn(ch, ch, 8, dil=d)) for d in dils])

    def forward(self, m):
        r = self.stem(m)
        for blk in self.blocks:
            r = r + blk(r)
        return r


class PBTNet(tb.AttnBBoxNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        # fuse="gate"：基类不建 257 通道的 fuse_conv；attn_head 在 fuse_conv 之前建，初始化与 orig band 逐参数相同
        super().__init__(use_attn=True, fuse="gate", **kw)
        torch.manual_seed(init_seed + 20000)
        self.pbt_reader = MapReader(32)
        self.pbt_fuse = nn.Sequential(nn.Conv2d(tb.BASE_CH * 8 + 32, tb.BASE_CH * 8, 1, bias=False),
                                      nn.BatchNorm2d(tb.BASE_CH * 8), nn.ReLU(inplace=True))
        self.pbt_seed = init_seed
        self._pbt_gen = None
        self.aux = {}

    def readout(self, feat, m):
        f = self.pbt_fuse(torch.cat([feat, self.pbt_reader(m)], dim=1))
        return self.heatmap_head(f), torch.sigmoid(self.wh_head(f)), self.offset_head(f)

    def readout_modules(self):
        return (self.pbt_reader, self.pbt_fuse, self.heatmap_head, self.wh_head, self.offset_head)

    def gen(self, device):
        if self._pbt_gen is None:          # 扰动专用的随机数流（不动全局 RNG），按 seed 固定
            self._pbt_gen = torch.Generator(device=device)
            self._pbt_gen.manual_seed(self.pbt_seed + 30000)
        return self._pbt_gen

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        m = bc.consume(self, torch.sigmoid(a_logit), band)     # 推理只走这条：band=None 时不用任何真值
        hm, wh, off = self.readout(feat, m)
        if self.training:
            self.aux.update(feat=feat, m_s=m)
        return hm, wh, off, a_logit


@contextlib.contextmanager
def bn_frozen_stats(modules):
    """附加前向期间 BN 的 momentum = 0：仍用当前 batch 的统计量归一化，但 running stats 不更新。"""
    bns = [m for mod in modules for m in mod.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [b.momentum for b in bns]
    for b in bns:
        b.momentum = 0.0
    try:
        yield
    finally:
        for b, mo in zip(bns, saved):
            b.momentum = mo


@torch.no_grad()
def corrupt(gt, ms, gen, o=OPTS):
    """模拟预测 band 的错误（fp32，GPU 上按图向量化，每张图独立随机）：
    厚度 ±1 格（3×3 max / min-pool）→ 0–2 条清零竖条（宽 2–6 格）→ 平移 ±1 格 → 幅度 × U(0.6, 1) → 3×3 模糊
    → 以 p = 0.5 并入学生自己的假 band（膨胀 5×5 的真值之外）。gt、ms：(B,1,56,56)。"""
    with torch.autocast(device_type=gt.device.type, enabled=False):
        g0 = gt.float()
        ms = ms.float()
        B, _, H, W = g0.shape
        dev = g0.device
        # 1 厚度
        m = g0
        if o["thick"]:
            t = torch.randint(0, 3, (B, 1, 1, 1), generator=gen, device=dev)
            dil = F.max_pool2d(m, 3, 1, 1)
            ero = 1.0 - F.max_pool2d(1.0 - m, 3, 1, 1)
            m = torch.where(t == 0, ero, torch.where(t == 2, dil, m))
        # 2 竖条
        S = int(o["max_stripes"])
        if S > 0:
            lo, hi = int(o["stripe_w"][0]), int(o["stripe_w"][1])
            ns = torch.randint(0, S + 1, (B, 1), generator=gen, device=dev)
            w = torch.randint(lo, hi + 1, (B, S), generator=gen, device=dev)
            x0 = (torch.rand((B, S), generator=gen, device=dev) * (W - w + 1).float()).floor().long()
            cols = torch.arange(W, device=dev)
            active = torch.arange(S, device=dev)[None] < ns                                    # (B,S)
            hit = (cols >= x0[..., None]) & (cols < (x0 + w)[..., None]) & active[..., None]   # (B,S,W)
            m = m * (1.0 - hit.any(1).float())[:, None, None, :]
        # 3 平移（零填充后按图 gather 裁剪）
        s = int(o["shift"])
        if s > 0:
            dy = torch.randint(-s, s + 1, (B, 1), generator=gen, device=dev)
            dx = torch.randint(-s, s + 1, (B, 1), generator=gen, device=dev)
            pad = F.pad(m, (s, s, s, s))
            ri = torch.arange(H, device=dev)[None] + s - dy        # out[y] = in[y − dy]
            ci = torch.arange(W, device=dev)[None] + s - dx
            m = pad.gather(2, ri[:, None, :, None].expand(B, 1, H, W + 2 * s))
            m = m.gather(3, ci[:, None, None, :].expand(B, 1, H, W))
        # 4 幅度 + 模糊
        a = o["amp_lo"] + (1.0 - o["amp_lo"]) * torch.rand((B, 1, 1, 1), generator=gen, device=dev)
        k = (_BLUR[:, None] * _BLUR[None]).to(dev) / 16.0
        m = F.conv2d(F.pad(m * a, (1, 1, 1, 1)), k[None, None])
        # 5 学生自己的假 band
        use = torch.rand((B, 1, 1, 1), generator=gen, device=dev) < o["p_clutter"]
        clutter = ms * (1.0 - F.max_pool2d(g0, 5, 1, 2))
        m = torch.where(use, torch.maximum(m, clutter), m)
        return m.clamp(0.0, 1.0)


def _det_loss(out, b):
    hm, wh, off = out
    return tp.focal_weighted(hm, b.hm, b.weight) + tb.masked_l1(wh, b.wh, b.weight) + tb.masked_l1(off, b.off, b.weight)


def extra_loss(model, b, arm):
    o = OPTS
    feat = model.aux["feat"].detach()
    ms = model.aux["m_s"]
    gt = b.band[:, :1].float()
    loss = torch.zeros((), device=feat.device)
    info = {}
    run_t = bool(o["teacher"]) and (arm != "unsup" or bool(o["unsup_teacher"]))
    run_kd = bool(o["kd"]) and arm != "unsup"
    if not (run_t or run_kd):
        return loss, info
    cuda = feat.device.type == "cuda"
    ac = lambda: torch.autocast(device_type=feat.device.type, dtype=torch.bfloat16, enabled=cuda)  # noqa: E731（与学生前向同精度）
    with bn_frozen_stats(model.readout_modules()):
        if run_t:
            mt = corrupt(gt, ms.detach(), model.gen(feat.device), o)
            with ac():
                lt = _det_loss(model.readout(feat, mt), b)
            loss = loss + o["lam_t"] * lt.float()
            info["t_det"] = lt.detach()
        if run_kd:
            with torch.no_grad(), ac():
                hg, whg, _ = model.readout(feat, gt)
            mk = ms.detach().float().requires_grad_(True)
            with ac():
                hk, whk, _ = model.readout(feat, mk)
            hk, whk, hg, whg = hk.float(), whk.float(), hg.float(), whg.float()
            pg = torch.sigmoid(hg)
            w = (torch.sigmoid(hk) - pg).abs().detach()
            bce = F.binary_cross_entropy_with_logits(hk, pg, reduction="none")
            npos = (b.weight > 0).sum().clamp(min=1).float()
            lkd = (w * bce).sum() / npos + o["kd_wh"] * tb.masked_l1(whk, whg, b.weight)
            gk, = torch.autograd.grad(lkd, mk)
            loss = loss + o["lam_kd"] * (ms.float() * gk.detach()).sum()
            info["kd"] = lkd.detach()
    return loss, info


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(PBTNet, seed, use_attn=True, extra_prefixes=("pbt_",), init_seed=seed)
