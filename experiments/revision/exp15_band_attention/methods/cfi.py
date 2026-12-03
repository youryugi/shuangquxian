"""cfi（设计提案 [5] P3）：反事实图干预——在网络里擦除 / 移植 / 空编辑单个目标的 band（必要性 + 不充分性）。

结构与 P2（methods/pbt.py）的读图器完全相同，没有教师前向、没有蒸馏：
  注意力头 attn_head（56×56 logit，与 orig 同初始化）不变；1 通道池化 concat 换成只看图的读图器 R
  （56×56 图 → 28×28×32，三层空洞残差，GroupNorm），R 的输出与 bottleneck 拼接后过 cfi_fuse（1×1，288 → 256）再进三个检测头。
  新模块的建法、顺序和随机种子（seed + 20000）与 pbt 相同，所以 lam_cf = 0 的 cfi 与 pbt 的 R-plain（teacher = kd = False）
  逐位相同：两者共用 R-plain 对照。
推理：forward(x, band=None) 只走普通通路（学生图 → R → 检测头），不做任何编辑、不用任何真值；m_s 经 bc.consume，
  __uniform / __gt 消融替换的就是 R 读到的那张图。

训练（trainer 的常规前向 + 检测损失 + 0.7·BCE+Dice 之外，extra_loss 里再跑最多两次只到热图头的读出前向）：
  每张图的目标实例区域 B_k（instance_regions，框来自 Batch.boxes() 的同一函数）：
    band arm = 框内（外扩 4 px）的 band 像素；落在几个框里的像素归"框隐含伪双曲线在该列竖直最近"的框（提案原文；
      bc.instance_masks 的"面积最小框"会把嵌套目标里邻居 band 的中段也算给小框，擦除时连邻居一起擦，标签却留着邻居）；
    boxmask arm = k 的整个填实框（含与邻框重叠的部分，提案原文）。
  软掩码 S_k = avgpool3(maxpool3(B_k))。q = 该图 m_s 的 20% 分位数（背景水平）。
  编辑都作用在 *预测的* 图 m_s 上（detach），主干特征 feat 也 detach；编辑的规划在 CPU 上做（fp32，确定性）。
  (E) 擦除：在"预测图上确实有这个目标的 band"的目标里均匀选一个 k（mean(m_s on B_k) − q ≥ erase_min；评审的致命缺陷：
      预测 band 缺失的目标上训练"没有 band 就没有检测"会重现实验 13 的强制依赖、丢召回——这些目标不擦，不教这条），
      m_e = m_s·(1 − S_k) + q·S_k；标签：热图去掉 k 的高斯（hm_e = 其余目标高斯的 max），k 的正样本格权重清零，其余目标不变。
  (T) 移植：在 B_k 非空的目标里均匀选一个 k，把 S_k 平移到背景处（目的格到每个真值中心的距离 ≥ 0.75·max(w_k, h_k)/8 + 2 格，
      平移后至少保留 50% 的掩码；没有合格位置就跳过），幅度 a = clamp(mean(m_s on B_k), 0.3, 1)：m_p = max(m_s, a·S_k 平移)；
      以 p = 0.5 再在第二个背景位置（离第一个也 ≥ 同样距离）做一次空编辑（同样的软擦除、填 q）。标签不变（那里没有目标）。
  L_cf = focal(读出(feat.detach(), m_e), hm_e, w_e) + focal(读出(feat.detach(), m_p), hm, w)，
  只计入真的做了编辑的图，按整个 batch 的正样本数归一（与主检测损失同一尺度）；总损失 += lam_cf·L_cf，lam_cf = 0.5。
  附加前向只训练读出部分（cfi_reader、cfi_fuse、heatmap_head）：feat 和 m_s 都 detach，主干和注意力头只由主通路的损失训练。
  附加前向期间 BN 的 momentum = 0（running stats 只来自主前向）。
arm：band / boxmask 如上（同一套编辑，区域来自各自的掩码）；unsup 的掩码全 0（trainer 置零）→ 没有实例区域，
  反事实损失恒为 0、附加前向不跑：unsup = R-plain unsup（与提案一致：lambda_att = 0、lambda_cf = 0）。
  诊断用的 cf-only arm = band arm 加 --lam-att 0（trainer 参数），不需要额外代码。
"""
from __future__ import annotations

import contextlib
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb

ARMS = ("band", "boxmask", "unsup")

OPTS = dict(
    lam_cf=0.5,        # 反事实损失的权重（提案定值）
    q_pct=0.2,         # 擦除填充值：每张图 m_s 的分位数
    erase_min=0.2,     # 擦除只选预测图上 band 明显的目标：mean(m_s on B_k) − q ≥ 此值（应对评审的致命缺陷，新增）
    amp_lo=0.3,        # 移植幅度 a = clamp(mean(m_s on B_k), amp_lo, 1)
    dist_mult=0.75,    # 移植 / 空编辑位置离每个真值中心 ≥ dist_mult·max(w_k, h_k)/8 + dist_add（28 格单位）
    dist_add=2.0,
    keep_min=0.5,      # 平移后至少保留这么多掩码（按软掩码质量）
    p_null=0.5,        # 移植前向里再做一次空编辑的概率
    band_assign="curve",   # band arm 里落在几个（外扩 4 px 的）框里的 band 像素归谁："curve" = 框隐含的伪双曲线（csx / P1 的
                           # box_curve）在该列离它竖直最近的框（提案原文）；"smallest" = bc.instance_masks 的面积最小框
    erase=True,        # 归因开关（正式 run 用默认值）
    transplant=True,
)


# ───────────────────────── 读图器（与 methods/pbt.py 的 MapReader 相同，复制一份以免随 pbt 改动） ─────────────────────────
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


class CFINet(tb.AttnBBoxNet):
    def __init__(self, use_attn=True, init_seed=0, **kw):
        assert use_attn
        # fuse="gate"：基类不建 257 通道的 fuse_conv；attn_head 的初始化与 orig band 逐参数相同
        super().__init__(use_attn=True, fuse="gate", **kw)
        torch.manual_seed(init_seed + 20000)
        self.cfi_reader = MapReader(32)
        self.cfi_fuse = nn.Sequential(nn.Conv2d(tb.BASE_CH * 8 + 32, tb.BASE_CH * 8, 1, bias=False),
                                      nn.BatchNorm2d(tb.BASE_CH * 8), nn.ReLU(inplace=True))
        self.cfi_seed = init_seed
        self._cfi_rng = None
        self.aux = {}

    def fused(self, feat, m):
        return self.cfi_fuse(torch.cat([feat, self.cfi_reader(m)], dim=1))

    def readout_hm(self, feat, m):
        return self.heatmap_head(self.fused(feat, m))

    def readout_modules(self):
        return (self.cfi_reader, self.cfi_fuse, self.heatmap_head)

    def rng(self):
        if self._cfi_rng is None:          # 编辑选择专用的随机数流（不动全局 RNG），按 seed 固定
            self._cfi_rng = random.Random(self.cfi_seed + 30000)
        return self._cfi_rng

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        m = bc.consume(self, torch.sigmoid(a_logit), band)     # 推理只走这条：band=None 时不用任何真值
        f = self.fused(feat, m)
        if self.training:
            self.aux.update(feat=feat, m_s=m)
        return self.heatmap_head(f), torch.sigmoid(self.wh_head(f)), self.offset_head(f), a_logit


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


def _implied_curve_y(bx, x):
    """框 bx (n, 4)（输入像素）隐含的伪双曲线（exp0 / exp6 box_curve，与 csx.curve_points 同式：地表 = 图顶，
    顶点在框顶中心下 th/2，翼端在框底角上 th/2，th = clamp(h/2, 2, 16)）在横坐标 x (P,) 处的纵坐标 (n, P)。"""
    x1, y1, x2, y2 = bx.unbind(1)
    w, h = x2 - x1, y2 - y1
    th = (h / 2).clamp(2.0, 16.0)
    yv = y1 + th / 2
    half = (w / 2).clamp(min=1.0)
    ye = torch.maximum(yv + 1.0, y2 - th / 2)
    a = yv.abs().clamp(min=1.0)
    q = (ye - yv) / a + 1.0
    s = (a * (q * q - 1.0).clamp(min=1e-6).sqrt() / half).clamp(0.5, 10.0)
    c2 = ((s * half / a) ** 2).view(-1, 1)
    u = (x.view(1, -1) - ((x1 + x2) / 2).view(-1, 1)) / half.view(-1, 1)
    return yv.view(-1, 1) + a.view(-1, 1) * (torch.sqrt(1.0 + c2 * u * u) - 1.0)


def instance_regions(mask, bx, arm, o=OPTS, dilate=4.0):
    """本 arm 掩码 mask (1, 56, 56) + 真值框 bx (n, 4) → 每个目标的实例区域 (n, 56, 56)。
    boxmask arm：k 的整个填实框（外扩 dilate 内的掩码像素，含与邻框重叠的部分；提案原文）。
    band arm：k 框内（外扩 dilate）的 band 像素；落在几个框里的像素按 band_assign 归一个框（默认 curve：隐含曲线竖直最近）。"""
    size = mask.shape[-1]
    stride = bc.IMG / size
    on = mask[0] > 0.5
    inside = bc.box_masks(bx, size, stride, dilate) > 0                      # (n, H, W)
    if arm == "boxmask":
        return (inside & on).float()
    if o["band_assign"] == "smallest":
        return bc.instance_masks(mask, bx, dilate)[0]
    c = (torch.arange(size, dtype=torch.float32, device=mask.device) + 0.5) * stride
    yc = _implied_curve_y(bx, c)                                             # (n, W)
    dist = (c.view(1, size, 1) - yc.view(-1, 1, size)).abs()                 # (n, H, W)：像素到各框曲线的竖直距离
    dist = torch.where(inside, dist, torch.full_like(dist, float("inf")))
    owner = dist.argmin(0)
    keep = inside.any(0) & on
    return torch.stack([(owner == k) & keep for k in range(bx.shape[0])]).float()


def _shift(S, sy, sx):
    """S (H, W) 平移 (sy, sx) 格（out[y, x] = S[y − sy, x − sx]），移出图的部分丢掉、移入的部分填 0（不回绕）。"""
    H, W = S.shape
    out = torch.zeros_like(S)
    if abs(sy) >= H or abs(sx) >= W:
        return out
    out[max(sy, 0):H + min(sy, 0), max(sx, 0):W + min(sx, 0)] = S[max(-sy, 0):H - max(sy, 0), max(-sx, 0):W - max(sx, 0)]
    return out


@contextlib.contextmanager
def _one_thread():
    """CPU 上全是小张量：多线程在满载的机器上只会互相等（实测 16 线程 + 逐个拷贝约 430 ms / batch，单线程 + 合并拷贝约 25 ms）。
    只在这段里用 1 个线程，出来后恢复。"""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(n)


@torch.no_grad()
def make_edits(ms, b, rng, arm, o=OPTS):
    with _one_thread():
        return _make_edits(ms, b, rng, arm, o)


def _make_edits(ms, b, rng, arm, o):
    """ms：(B,1,56,56) 预测图（detach）。编辑的规划和构造在 CPU 上做（fp32，确定性；全是 56×56 的小张量，
    放 GPU 上是几百个小 kernel 加逐图同步，GPU 满载时更慢），结果一次拷回 GPU。返回 dict：
    me (B,1,56,56) 擦除后的图、hm_e / w_e 擦除后的标签、e_on (B,) 哪些图做了擦除；
    mp 移植（+ 空编辑）后的图、t_on (B,) 哪些图做了移植；log 日志统计。"""
    dev = ms.device
    B = ms.shape[0]
    # 一次拷回 CPU（GPU 满载时每次小拷贝都要等一个时间片）
    packed = torch.cat([t.float().reshape(B, -1) for t in (ms, b.band, b.hm, b.weight, b.wh, b.off)], 1).cpu()
    ms, band, hm, weight, wh, off = torch.split(packed, [t[0].numel() for t in (ms, b.band, b.hm, b.weight, b.wh, b.off)], 1)
    ms, band = ms.reshape(b.band.shape), band.reshape(b.band.shape)
    hm, weight = hm.reshape(b.hm.shape), weight.reshape(b.weight.shape)
    wh, off = wh.reshape(b.wh.shape), off.reshape(b.off.shape)
    boxes = bc.boxes_from_targets(wh, off, weight)          # 与 Batch.boxes() 同一函数
    B, _, H, W = ms.shape
    G = bc.G_DET
    sig2 = 2.0 * float(tb.HM_SIGMA) ** 2
    me, mp = ms.clone(), ms.clone()
    hm_e, w_e = hm.clone(), weight.clone()
    e_on, t_on = torch.zeros(B), torch.zeros(B)
    qi = int(round(float(o["q_pct"]) * (H * W - 1)))
    q = ms.flatten(1).sort(dim=1).values[:, qi].tolist()                    # 每张图的背景水平
    ar = torch.arange(G, dtype=torch.float32)
    yy = torch.arange(H, dtype=torch.float32)
    xx = torch.arange(W, dtype=torch.float32)
    log = dict(n_img=0, n_e=0, n_t=0, n_null=0, contrast=0.0, gerr=0.0)
    for i in range(B):
        bx = boxes[i].float()
        n = bx.shape[0]
        if n == 0:
            continue
        log["n_img"] += 1
        qv = q[i]
        inst = instance_regions(band[i], bx, arm, o)                             # (n,56,56)：本 arm 掩码的实例区域
        S = F.avg_pool2d(F.max_pool2d(inst[:, None], 3, 1, 1), 3, 1, 1)[:, 0]   # 软掩码
        area = inst.sum((1, 2))
        mean_k = (ms[i, 0] * inst).sum((1, 2)) / area.clamp(min=1.0)
        fx = (bx[:, 0] + bx[:, 2]) / 2.0 / bc.S_DET                              # 热图格单位（= 渲染高斯时的 fx、fy）
        fy = (bx[:, 1] + bx[:, 3]) / 2.0 / bc.S_DET
        bw, bh = bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]
        Gk = torch.exp(-((ar.view(1, 1, G) - fx.view(n, 1, 1)) ** 2 + (ar.view(1, G, 1) - fy.view(n, 1, 1)) ** 2) / sig2)
        log["gerr"] = max(log["gerr"], float((Gk.amax(0) - hm[i, 0]).abs().max()))

        # (E) 擦除：只在预测图上 band 明显的目标里选
        elig = [k for k in range(n) if area[k] > 0 and float(mean_k[k]) - qv >= float(o["erase_min"])]
        pos = torch.nonzero(weight[i, 0] > 0).tolist()                           # [(y, x)]
        if o["erase"] and elig and pos:
            k = elig[rng.randrange(len(elig))]
            me[i, 0] = ms[i, 0] * (1.0 - S[k]) + qv * S[k]
            others = torch.cat([Gk[:k], Gk[k + 1:]]).amax(0) if n > 1 else torch.zeros_like(Gk[0])
            hm_e[i, 0] = torch.where(Gk[k] > others, others, hm[i, 0])          # k 的高斯占主导的格换成其余目标的 max
            fxk, fyk = float(fx[k]), float(fy[k])
            py, px = min(pos, key=lambda p: (p[1] - fxk) ** 2 + (p[0] - fyk) ** 2)
            w_e[i, 0, py, px] = 0.0
            e_on[i] = 1.0
            log["n_e"] += 1
            log["contrast"] += float(mean_k[k]) - qv

        # (T) 移植 + 空编辑
        telig = [k for k in range(n) if area[k] > 0]
        if o["transplant"] and telig:
            k = telig[rng.randrange(len(telig))]
            r = float(o["dist_mult"]) * float(max(bw[k], bh[k])) / bc.S_DET + float(o["dist_add"])
            cy0 = int(min(max(round(float(fy[k])), 0), G - 1))
            cx0 = int(min(max(round(float(fx[k])), 0), G - 1))
            dy, dx = ar - cy0, ar - cx0                                          # 目的格 (ty, tx) ↔ 28 格平移 (dy, dx)
            d2 = (fy[k] + dy).view(G, 1, 1).sub(fy.view(1, 1, n)) ** 2 + (fx[k] + dx).view(1, G, 1).sub(fx.view(1, 1, n)) ** 2
            ok_d = (d2 >= r * r).all(-1)                                         # (G, G)：离每个真值中心都够远
            Ry = (((yy.view(1, H) + 2 * dy.view(G, 1)) >= 0) & ((yy.view(1, H) + 2 * dy.view(G, 1)) < H)).float()
            Cx = (((xx.view(1, W) + 2 * dx.view(G, 1)) >= 0) & ((xx.view(1, W) + 2 * dx.view(G, 1)) < W)).float()
            kept = Ry @ S[k] @ Cx.t()                                            # (G, G)：56 格上平移 (2dy, 2dx) 后留在图内的质量
            ok_k = kept >= float(o["keep_min"]) * float(S[k].sum())
            cand = torch.nonzero(ok_d & ok_k).tolist()
            if cand:
                ty, tx = cand[rng.randrange(len(cand))]
                Ssh = _shift(S[k], 2 * (ty - cy0), 2 * (tx - cx0))
                a = min(max(float(mean_k[k]), float(o["amp_lo"])), 1.0)
                m = torch.maximum(ms[i, 0], a * Ssh)
                if rng.random() < float(o["p_null"]):
                    cand2 = [(y2, x2) for y2, x2 in cand if (y2 - ty) ** 2 + (x2 - tx) ** 2 >= r * r]
                    if cand2:
                        y2, x2 = cand2[rng.randrange(len(cand2))]
                        Sn = _shift(S[k], 2 * (y2 - cy0), 2 * (x2 - cx0))
                        m = m * (1.0 - Sn) + qv * Sn
                        log["n_null"] += 1
                mp[i, 0] = m
                t_on[i] = 1.0
                log["n_t"] += 1
    outs = (me, mp, hm_e, w_e, e_on.view(B, 1), t_on.view(B, 1))
    g = torch.split(torch.cat([t.reshape(B, -1) for t in outs], 1).to(dev), [t[0].numel() for t in outs], 1)   # 一次拷回 GPU
    me, mp, hm_e, w_e = (x.reshape(t.shape) for x, t in zip(g[:4], outs[:4]))
    return dict(me=me, mp=mp, hm_e=hm_e, w_e=w_e, e_on=g[4].reshape(B), t_on=g[5].reshape(B), log=log)


def focal_per_image(logit, hm, weight, alpha=2.0, beta=4.0):
    """tp.focal_weighted 的逐图版（不归一）：返回 (B,)。"""
    pred = torch.sigmoid(logit)
    pos = weight * (1.0 - pred) ** alpha * torch.log(pred.clamp(min=1e-6))
    neg = (1.0 - hm) ** beta * (1.0 - (weight > 0).to(weight.dtype)) * pred ** alpha * torch.log((1.0 - pred).clamp(min=1e-6))
    return -(pos + neg).flatten(1).sum(1)


def extra_loss(model, b, arm):
    o = OPTS
    feat = model.aux["feat"]
    loss = torch.zeros((), device=feat.device)
    info = {}
    lam = float(o["lam_cf"])
    # unsup：trainer 已把掩码置零，没有任何实例区域 → 反事实损失恒为 0（不跑附加前向）
    if arm == "unsup" or lam == 0.0 or not (o["erase"] or o["transplant"]):
        return loss, info
    feat = feat.detach()
    ms = model.aux["m_s"].detach().float()
    ed = make_edits(ms, b, model.rng(), arm, o)
    lg = ed["log"]
    norm = b.weight.float().sum().clamp(min=1.0)
    cuda = feat.device.type == "cuda"
    ac = lambda: torch.autocast(device_type=feat.device.type, dtype=torch.bfloat16, enabled=cuda)  # noqa: E731（与主前向同精度）
    info = dict(cf_erase=0.0, cf_tp=0.0)
    with bn_frozen_stats(model.readout_modules()):
        if lg["n_e"] > 0:
            with ac():
                he = model.readout_hm(feat, ed["me"])
            le = (focal_per_image(he.float(), ed["hm_e"], ed["w_e"]) * ed["e_on"]).sum() / norm
            loss = loss + lam * le
            info["cf_erase"] = float(le.detach())
        if lg["n_t"] > 0:
            with ac():
                hp = model.readout_hm(feat, ed["mp"])
            lt = (focal_per_image(hp.float(), b.hm.float(), b.weight.float()) * ed["t_on"]).sum() / norm
            loss = loss + lam * lt
            info["cf_tp"] = float(lt.detach())
    n_img = max(lg["n_img"], 1)
    info.update(e_frac=lg["n_e"] / n_img, t_frac=lg["n_t"] / n_img, null_frac=lg["n_null"] / n_img,
                e_contrast=lg["contrast"] / max(lg["n_e"], 1), g_err=lg["gerr"])
    return loss, info


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(CFINet, seed, use_attn=True, extra_prefixes=("cfi_",), init_seed=seed)
