"""PBR：pbt 的读图器改读"脊对比图"（ridge-contrast reader input）。

与 pbt.py 相同的一切：结构（注意力头 + 只看图的读图器 R + pbt_fuse + 三个检测头）、参数名（pbt_*）和初始化（与 pbt 同 seed
逐参数相同）、学生 / 教师 / 蒸馏三条通路、BN 的处理、扰动的五个步骤和它的随机数流（seed + 30000，抽取顺序不变）。
唯一的改动：读图器读到的每一张图——学生预测图（含推理）、教师的扰动真实图、蒸馏用的干净真实图——都先过一个固定、
无参数的脊对比算子（fp32，只用切片 / 拼接 / maximum / relu，可导，反传确定）：

    Mb = [.25 .5 .25] 可分离模糊（边缘复制）
    r  = Mb − ½·[max(Mb↑5, Mb↓4) + max(Mb↑4, Mb↓5)]       ↑k / ↓k = 读上方 / 下方第 k 行，越界读边缘行（截断）
    读图器输入 = relu(r)    （1 通道，56×56）

±18 px 在 56×56（4 px 一格）上是 ±4.5 格。bst 的脊对比表按半行（2 px）算：一格的上半行读 (i−5, i+4)、下半行读 (i−4, i+5)；
½·[…] 就是这两个半行的平均，即 r(i, j) = ½·(R_bst[2i, j] + R_bst[2i+1, j])（两侧读原图 A 时逐元素成立，_pbr_check.py 检查）。
这样算子上下对称。模糊按 0.25·(左 + 右) + 0.5·中 的顺序算：常数图模糊后逐位不变，所以均匀图（推理消融 uniform）的读图器输入
逐位为 0——uniform 消融等于读图器什么都看不到（pbt 里还能看到均值）。

与口述规格的两处差别（都是为了 band 特异性；数字来自 _pbr_check.py，f0 的 HBAT 框 / band，2026-12-01）：
  1 两侧读模糊后的图 Mb（OPTS flank="blur"），不读原图 A（flank="raw"，bst / hta 的写法）。两侧读 A 时，填实框左右边
    外侧那一列 Mb = 0.25（横向模糊带进来的）、同一列的 A 上下都是 0，r = 0.25 贯穿整个框高：框的左右边界和高度以两条竖线
    漏给读图器——93 % 的真实框（ds2、ds1old 都是）在框 ±1 格内有 ≥ 0.25 的脊，框图 / band 图的脊总量比 0.14（ds2）/ 0.22（ds1old）。
    两侧读 Mb 后：比 0.020 / 0.099；细 band 的脊基本不变（两侧离 band 4–5 格，模糊只扩 1 格；HBAT 厚 12 px 的曲线
    沿 98 % 的列为正，陡段 ≥ 87.5 %）。（"max" = 两侧读 max(A, Mb)：框更干净，但真实 band 格的覆盖从 83 % 掉到 69 %。）
    像脊的细框（flank="blur"）：框在图中间、高 ≤ 40 px（56 格上 ≤ 10 行）时 relu(r) > 0，最大值 1（≤ 20 px）/ 0.75（28）
    / 0.5（32）/ 0.25（36）/ 0.125（40）；≥ 42 px 为 0；贴上 / 下边的框任何高度都为 0（边缘复制）。
    真实框高 ≤ 40 px 的比例：ds2 12 %（≤ 32 px 2 %），ds1old 32 %（≤ 32 px 27 %，小 pipe 框）——ds1old 上 box-mask arm
    的读图器仍能从小框拿到信号，band 特异性"按构造"主要在 ds2 上成立。
  2 教师的扰动在脊域里做（OPTS corrupt_domain="ridge"）：m_t = corrupt_r(relu(r(GT)), relu(r(m_s)), GT)，即 pbt 的五步
    （厚度 ±1 / 0–2 条清零竖条 / 平移 ±1 / 幅度 + 3×3 模糊 / 以 0.5 的概率并入学生的假 band）原样作用在脊图上；
    学生假 band 的剔除区仍是原始 GT 的 5×5 膨胀（与 pbt 同义）。每一步都把全 0 图映射成全 0 图，所以脊图为 0 的
    填实框 / 均匀图在教师前向里不会长出任何脊（假 band 部分是学生自己的脊图，推理时一样能看到）。
    按规格的顺序 relu(r(corrupt(GT)))（corrupt_domain="map"）会长出来：非脊框（干净框图在框 ±1 格内脊为 0）中
    11 %（ds2）/ 12.5 %（ds1old）的（框, 抽样）在框 ±1 格内出现 > 0.05 的脊（> 0.25：0.7 % / 2.4 %）；单开 3×3 模糊
    就有 11 % / 14 %（软化的上下边让 r ≤ 0 的阈值从 40 px 升到约 48 px），腐蚀（框变细）和零填充平移（贴边的框离开边缘，
    ds1old > 0.25 的 3.3 %）再加一些。脊域：ds2 为 0，ds1old 0.4 %（全是相邻细框的脊被膨胀 / 平移一格挪进来）。
    脊域扰动下 band 格上教师输入 > 0.05 的比例 0.61（map 域 0.47）。
arm、损失、权重、推理与 pbt 相同：band / boxmask 的教师输入和蒸馏目标来自 trainer 给的掩码；unsup 的掩码全 0（教师只看到
学生自己的脊图或空图，不做 KD）。推理 forward(x, band=None) 只走学生通路。pbr_identity = True（只用于检查）时不做脊变换，
此时整个训练步（前向、extra_loss、梯度）与 pbt 逐位相同。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb

from . import pbt

ARMS = ("band", "boxmask", "unsup")

OPTS = dict(pbt.OPTS)
OPTS.update(
    flank="blur",              # 脊对比两侧读 blur(A)（"raw" = 读 A，bst / hta 的写法；"max" = 读 max(A, blur A)；只用于对照）
    corrupt_domain="ridge",    # 教师扰动在脊域里做（"map" = 先扰动原图再取脊，规格原文的顺序；只用于对照）
)


# ───────────────────────── 脊对比算子（fp32、无参数、可导） ─────────────────────────
def _blur(M):
    """[.25 .5 .25] 可分离模糊，边缘复制。M (..., H, W)。按 0.25·(a + c) + 0.5·b 计算：常数图逐位不变。"""
    P = torch.cat([M[..., :1, :], M, M[..., -1:, :]], dim=-2)
    M = 0.25 * (P[..., :-2, :] + P[..., 2:, :]) + 0.5 * P[..., 1:-1, :]
    P = torch.cat([M[..., :1], M, M[..., -1:]], dim=-1)
    return 0.25 * (P[..., :-2] + P[..., 2:]) + 0.5 * P[..., 1:-1]


def _above(M, k):
    """out[i] = M[max(i − k, 0)]（读上方第 k 行，越界读第 0 行）。"""
    top = M[..., :1, :].expand(*M.shape[:-2], k, M.shape[-1])
    return torch.cat([top, M[..., :M.shape[-2] - k, :]], dim=-2)


def _below(M, k):
    """out[i] = M[min(i + k, H − 1)]（读下方第 k 行，越界读最后一行）。"""
    bot = M[..., -1:, :].expand(*M.shape[:-2], k, M.shape[-1])
    return torch.cat([M[..., k:, :], bot], dim=-2)


def ridge_contrast(M, flank="blur"):
    """M (B, 1, 56, 56) → r（未 relu），fp32。两侧 = ±4.5 格（= ±18 px）：半行 (i−5, i+4) 与 (i−4, i+5) 的平均。"""
    assert M.shape[-2] == bc.G_ATT and M.shape[-1] == bc.G_ATT, M.shape
    with torch.autocast(device_type=M.device.type, enabled=False):
        M = M if M.dtype == torch.float64 else M.float()      # float64 只用于 gradcheck
        Mb = _blur(M)
        Fl = {"blur": Mb, "raw": M, "max": None}[flank]
        if Fl is None:
            Fl = torch.maximum(M, Mb)
        f1 = torch.maximum(_above(Fl, 5), _below(Fl, 4))
        f2 = torch.maximum(_above(Fl, 4), _below(Fl, 5))
        return Mb - 0.5 * (f1 + f2)


def ridge_input(M, flank="blur"):
    """读图器的输入 relu(r)。"""
    return F.relu(ridge_contrast(M, flank))


# ───────────────────────── 模型 ─────────────────────────
class PBRNet(pbt.PBTNet):
    """PBTNet + 读图器前的脊变换。不加任何参数：state_dict 与同 seed 的 PBTNet 逐位相同。"""

    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)
        self.pbr_identity = False      # 只用于检查：True = 跳过脊变换（整个模型退回 pbt）

    def to_reader(self, m):
        return m if self.pbr_identity else ridge_input(m, OPTS["flank"])

    def read_ridge(self, feat, r):
        """r 已是读图器输入（脊图）。"""
        return pbt.PBTNet.readout(self, feat, r)

    def readout(self, feat, m):
        """m 是注意力图（任意来源）：先取脊再读。PBTNet.forward 经这里，所以学生通路和推理都读脊图。"""
        return self.read_ridge(feat, self.to_reader(m))


@torch.no_grad()
def corrupt_r(g, s, g_raw, gen, o=OPTS):
    """pbt.corrupt 的逐行复制，只有学生假 band 的剔除区改用 g_raw：
    g = 要扰动的图（脊域：relu(r(GT))），s = 学生的图（脊域：relu(r(m_s))），g_raw = 原始 GT 掩码（剔除区 = 5×5 膨胀）。
    随机数的抽取顺序、个数与 pbt.corrupt 相同；g = g_raw、s = m_s 时与 pbt.corrupt(g_raw, m_s) 逐位相同。"""
    with torch.autocast(device_type=g.device.type, enabled=False):
        g0 = g.float()
        s = s.float()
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
            active = torch.arange(S, device=dev)[None] < ns
            hit = (cols >= x0[..., None]) & (cols < (x0 + w)[..., None]) & active[..., None]
            m = m * (1.0 - hit.any(1).float())[:, None, None, :]
        # 3 平移（零填充）
        sh = int(o["shift"])
        if sh > 0:
            dy = torch.randint(-sh, sh + 1, (B, 1), generator=gen, device=dev)
            dx = torch.randint(-sh, sh + 1, (B, 1), generator=gen, device=dev)
            pad = F.pad(m, (sh, sh, sh, sh))
            ri = torch.arange(H, device=dev)[None] + sh - dy
            ci = torch.arange(W, device=dev)[None] + sh - dx
            m = pad.gather(2, ri[:, None, :, None].expand(B, 1, H, W + 2 * sh))
            m = m.gather(3, ci[:, None, None, :].expand(B, 1, H, W))
        # 4 幅度 + 模糊
        a = o["amp_lo"] + (1.0 - o["amp_lo"]) * torch.rand((B, 1, 1, 1), generator=gen, device=dev)
        k = (pbt._BLUR[:, None] * pbt._BLUR[None]).to(dev) / 16.0
        m = F.conv2d(F.pad(m * a, (1, 1, 1, 1)), k[None, None])
        # 5 学生自己的假 band（剔除原始 GT 的 5×5 膨胀区）
        use = torch.rand((B, 1, 1, 1), generator=gen, device=dev) < o["p_clutter"]
        clutter = s * (1.0 - F.max_pool2d(g_raw.float(), 5, 1, 2))
        m = torch.where(use, torch.maximum(m, clutter), m)
        return m.clamp(0.0, 1.0)


def teacher_input(model, gt, ms, gen, o=OPTS):
    """教师前向的读图器输入（no_grad）。gt：本 arm 的掩码 (B,1,56,56)；ms：学生图（detach）。"""
    with torch.no_grad():
        if model.pbr_identity or o["corrupt_domain"] == "map":
            return model.to_reader(corrupt_r(gt, ms, gt, gen, o))
        return corrupt_r(model.to_reader(gt), model.to_reader(ms), gt, gen, o)


def extra_loss(model, b, arm):
    """与 pbt.extra_loss 同一流程；教师输入走 teacher_input，干净真实图 / 学生图经 readout（内部取脊）。"""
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
    ac = lambda: torch.autocast(device_type=feat.device.type, dtype=torch.bfloat16, enabled=cuda)  # noqa: E731
    with pbt.bn_frozen_stats(model.readout_modules()):
        if run_t:
            mt = teacher_input(model, gt, ms.detach(), model.gen(feat.device), o)
            with ac():
                lt = pbt._det_loss(model.read_ridge(feat, mt), b)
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
    if not model.pbr_identity:
        with torch.no_grad():   # 诊断：学生图的脊（读图器实际看到的量）在全图上的均值
            info["ridge_s"] = model.to_reader(ms.detach()).mean()
    return loss, info


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(PBRNet, seed, use_attn=True, extra_prefixes=("pbt_",), init_seed=seed)
