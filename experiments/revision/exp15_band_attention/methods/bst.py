"""BST：框种子的 band 追踪头（实验 15 方案 6，box-seeded band-tracing heads）。

两级 CenterNet 头，中间是一个固定、无参数的追踪算子：
  第 1 级 = 论文原网络（band 注意力头 A 56×56 + concat 融合 + hm1 / wh1 / off1），与 orig.py 逐参数配对。
  追踪（no_grad，A detach）：每个 28×28 格用自己的第 1 级框（detach）做种子，在 A 上搜 180 个双曲线假设
      顶点 x = cx + {−0.25, 0, 0.25}·max(w, 32)，顶点 y = y1 + {−4, 0, 4, 8, 12, 16}，斜率 geomspace(0.7, 6, 10)；
      每个假设沿 HBAT 模型 y = yv·sqrt(1 + (s·dx/yv)²) 向两侧各走 35 步（4 px），
      脊对比 r = blur(A)(p) − max(A(p − 18), A(p + 18))，支持 p = sigmoid((r − 0.15)/0.05)，补一步断点，存活 L = 累乘；
      延伸 E = 4·ΣL，得分 = r_apex + ΣL·r，取最高的假设 → 追踪框 T。
  第 2 级：描述子 D（12 通道）+ 特征投影 P（16 通道）
      门 g（每边一个）= valid · sigmoid(4·(score − 2) + MLP([P, D]))，MLP 末层零初始化（起点 = 事后规则）；
      第 1 级框与 T 软并集（只扩大）→ wh2 / off2；hm2 = hm1 + conv([P, D])（末层零初始化）。
  返回 (hm2, wh2, off2, a_logit)，tb.predict 原样解码。extra_loss 给第 1 级加同样的检测损失（权重 1）。

注意力图 A 只经 bc.consume 一次，融合与追踪都用它（uniform / gt 消融两处一起换）。
训练时的块丢弃只乘在脊上读数 blur(A) 上、两侧 A(p ∓ 18) 不丢：丢弃只会删支持、不会造假脊（与方案原文"整张 A 乘掩码"的差别，见审查记录）。
填实的框图上 r ≤ 0（两侧和中心一样高），均匀图上 r = 0：追踪为空，门关，输出退回第 1 级（hm2 仍经 D）。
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
    delta=18.0,          # 脊对比两侧的竖直距离（px）
    kappa=0.15, temp=0.05,   # 支持 p = sigmoid((r − kappa) / temp)
    nk=35, step=4.0,     # 每侧步数、步长（px）
    apex_x=[-0.25, 0.0, 0.25],            # × max(w, 32)
    apex_y=[-4.0, 0.0, 4.0, 8.0, 12.0, 16.0],   # 相对种子框上沿（px）
    n_slopes=10, s_min=0.7, s_max=6.0,
    th0=14.0,            # 追踪框上下各加 th0 / 2
    min_len=16.0,        # valid = E_L + E_R ≥ min_len
    score_thr=2.0, w_s=4.0,   # 门的规则项 w_s·(score − score_thr)
    drop_p=0.25, drop_block=2,   # 训练时追踪的"脊上"读数做块丢弃（28×28 块 = 8×8 px；两侧读数不丢），专用 generator（seed + 30000）
    lam_s1=1.0,          # 第 1 级检测损失权重
    chunk=196,           # 追踪按格分块（只影响显存，不影响结果）
    trace_grad_A=False,  # 只实现了 False：追踪里 A 不回传梯度
)


def _blur(A):
    """A (B, 56, 56) → [.25 .5 .25] 可分离模糊，边缘复制（与 numpy 参照同序；不用 conv，避开 TF32）。"""
    P = torch.cat([A[:, :1], A, A[:, -1:]], 1)
    Bm = 0.25 * P[:, :-2] + 0.5 * P[:, 1:-1] + 0.25 * P[:, 2:]
    P = torch.cat([Bm[:, :, :1], Bm, Bm[:, :, -1:]], 2)
    return 0.25 * P[:, :, :-2] + 0.5 * P[:, :, 1:-1] + 0.25 * P[:, :, 2:]


class BSTNet(tb.AttnBBoxNet):
    def __init__(self, init_seed=0, **kw):
        super().__init__(**kw)
        assert self.use_attn and self.fuse == "concat"
        self.seed = seed = init_seed
        torch.manual_seed(seed + 20000)
        mid = bc.MID
        self.bst_proj = nn.Sequential(nn.Conv2d(mid, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True))
        self.bst_gate = nn.Sequential(nn.Conv2d(28, 32, 1), nn.ReLU(inplace=True), nn.Conv2d(32, 4, 1))
        self.bst_hm = nn.Sequential(nn.Conv2d(28, 32, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
        for m in (self.bst_gate[-1], self.bst_hm[-1]):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self._gen = None
        self.bst_force_gate = None    # 只用于检查：把门固定成常数（0 = 关）
        self.aux = {}

    # ───────────────────────── 追踪（no_grad，fp32） ─────────────────────────
    def _generator(self, dev):
        if self._gen is None or self._gen.device != dev:
            self._gen = torch.Generator(device=dev)
            self._gen.manual_seed(self.seed + 30000)
        return self._gen

    @torch.no_grad()
    def _trace(self, A, wh1, off1):
        """A (B, 1, 56, 56)，wh1 / off1 (B, 2, 28, 28)，全部已 detach、fp32。返回追踪结果 dict（每项 (B, 28, 28)）与种子框。"""
        o = OPTS
        B, dev = A.shape[0], A.device
        G, S, Ga = bc.G_DET, bc.S_DET, bc.G_ATT
        A = A[:, 0]
        Aon = A
        if self.training and o["drop_p"] > 0:
            # 块丢弃只作用于"脊上"读数（blur 那一项），两侧 A(p ∓ 18) 用未丢弃的图：
            # 这样丢弃只能删掉支持（r_train ≤ r_eval 逐点成立），不会在填实的框图 / 均匀图上挖洞造出假脊
            # （审查修正：原来整张图乘掩码时，填实框图在训练里 62–88 % 的真值框种子被规则门打开，测试时为 0）。
            k = o["drop_block"]
            keep = (torch.rand((B, Ga // k, Ga // k), generator=self._generator(dev), device=dev) >= o["drop_p"]).float()
            Aon = A * keep.repeat_interleave(k, 1).repeat_interleave(k, 2)
        Ab = _blur(Aon)
        Af, Abf = A.reshape(B, -1), Ab.reshape(B, -1)
        delta, step, nk = float(o["delta"]), float(o["step"]), int(o["nk"])
        # 脊对比表 R：按 q = floor(Y / 2)（112 行）× 56 列预先算好，floor((Y ∓ 18) / 4) = floor((q ∓ 9) / 2) 精确成立
        assert delta == 18.0 and step == 4.0 and S == 8 and Ga == 56
        nq = 2 * Ga
        q = torch.arange(nq, device=dev)
        r_on = q // 2
        r_up = torch.div(q - 9, 2, rounding_mode="floor").clamp(0, Ga - 1)
        r_dn = torch.div(q + 9, 2, rounding_mode="floor").clamp(0, Ga - 1)
        R = (Ab[:, r_on] - torch.maximum(A[:, r_up], A[:, r_dn])).reshape(B, -1)       # (B, 112·56)

        # 种子（第 1 级框，偏移与解码一样截到 ±0.5）
        yi, xi = torch.meshgrid(torch.arange(G, device=dev, dtype=torch.float32),
                                torch.arange(G, device=dev, dtype=torch.float32), indexing="ij")
        oc = off1.clamp(-0.5, 0.5)
        cx = (xi + oc[:, 0]) * S; cy = (yi + oc[:, 1]) * S
        w = wh1[:, 0] * bc.IMG; h = wh1[:, 1] * bc.IMG
        seed_box = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)        # (B, 4, 28, 28)
        N = G * G
        cxf, wf, y1f = cx.reshape(B, N), w.reshape(B, N), (cy - h / 2).reshape(B, N)
        axo = torch.tensor(o["apex_x"], device=dev, dtype=torch.float32)
        ayo = torch.tensor(o["apex_y"], device=dev, dtype=torch.float32)
        sl = torch.tensor([math.exp(v) for v in torch.linspace(math.log(o["s_min"]), math.log(o["s_max"]), o["n_slopes"],
                                                               dtype=torch.float64).tolist()], device=dev, dtype=torch.float32)
        nx, ny, ns = len(axo), len(ayo), len(sl)
        XV = cxf[..., None] + axo * torch.clamp(wf, min=32.0)[..., None]                  # (B, N, nx)
        YV = torch.clamp(y1f[..., None] + ayo, min=2.0)                                     # (B, N, ny)
        # 顶点处的脊对比（与 numpy 参照一样逐项截断）
        col0 = torch.floor(XV / 4).long().clamp(0, Ga - 1)                                  # (B, N, nx)
        row_on = torch.floor(YV / 4).long().clamp(0, Ga - 1)
        row_up = torch.floor((YV - delta).clamp(0, bc.IMG - 1) / 4).long().clamp(0, Ga - 1)
        row_dn = torch.floor((YV + delta).clamp(0, bc.IMG - 1) / 4).long().clamp(0, Ga - 1)

        def g2(Ff, rows):   # (B, N, ny) 行 × (B, N, nx) 列 → (B, N, nx, ny)
            idx = (rows[:, :, None, :] * Ga + col0[..., None]).reshape(B, -1)
            return torch.gather(Ff, 1, idx).reshape(B, N, nx, ny)
        r_apex = g2(Abf, row_on) - torch.maximum(g2(Af, row_up), g2(Af, row_dn))           # (B, N, nx, ny)

        kk = torch.arange(1, nk + 1, device=dev)
        dx = step * kk.float()                                                               # (nk,)
        colb = torch.floor(XV / 4).long()                                                    # 未截断：floor((xv ± 4k)/4) = floor(xv/4) ± k
        out = {k: [] for k in ("score", "EL", "ER", "xv", "yv", "s")}
        H = nx * ny * ns
        ch = int(o["chunk"])
        for c0 in range(0, N, ch):
            c1 = min(N, c0 + ch); n = c1 - c0
            yv = YV[:, c0:c1]                                                                # (B, n, ny)
            Y = yv[..., None, None] * torch.sqrt(1 + (sl[:, None] * dx / yv[..., None, None]) ** 2)   # (B, n, ny, ns, nk)
            qy = torch.floor(Y / 2).long()
            qv = qy < nq
            qrow = qy.clamp(max=nq - 1) * Ga                                                 # (B, n, ny, ns, nk)
            sc = r_apex[:, c0:c1, :, :, None].expand(B, n, nx, ny, ns).clone()
            E = []
            for sg in (-1, 1):
                col = colb[:, c0:c1, :, None] + sg * kk                                     # (B, n, nx, nk)
                cv = (col >= 0) & (col < Ga)
                idx = qrow[:, :, None] + col.clamp(0, Ga - 1)[:, :, :, None, None, :]      # (B, n, nx, ny, ns, nk)
                r = torch.gather(R, 1, idx.reshape(B, -1)).reshape(idx.shape)
                v = qv[:, :, None] & cv[:, :, :, None, None, :]
                p = torch.sigmoid((r - o["kappa"]) / o["temp"]) * v
                pt = torch.maximum(p, F.pad(p[..., 1:], (0, 1)))
                L = torch.cumprod(pt, -1)
                E.append(step * L.sum(-1))
                sc += (L * r).sum(-1)
            sc = sc.reshape(B, n, H)
            hb = sc.argmax(-1)                                                               # 并列取第一个（同 numpy）
            ix, iy, is_ = hb // (ny * ns), (hb // ns) % ny, hb % ns
            out["score"].append(sc.gather(-1, hb[..., None])[..., 0])
            out["EL"].append(E[0].reshape(B, n, H).gather(-1, hb[..., None])[..., 0])
            out["ER"].append(E[1].reshape(B, n, H).gather(-1, hb[..., None])[..., 0])
            out["xv"].append(XV[:, c0:c1].gather(-1, ix[..., None])[..., 0])
            out["yv"].append(yv.gather(-1, iy[..., None])[..., 0])
            out["s"].append(sl[is_])
        res = {k: torch.cat(v, 1).reshape(B, G, G) for k, v in out.items()}
        xv, yv, s, EL, ER = res["xv"], res["yv"], res["s"], res["EL"], res["ER"]
        ext = torch.maximum(EL, ER)
        th = o["th0"] / 2
        res["T"] = torch.stack([(xv - EL).clamp(min=0), (yv - th).clamp(min=0), (xv + ER).clamp(max=bc.IMG),
                                (yv * torch.sqrt(1 + (s * ext / yv) ** 2) + th).clamp(max=bc.IMG)], 1)     # (B, 4, 28, 28)
        res["valid"] = (EL + ER >= o["min_len"]).float()
        res["seed_box"], res["cx"] = seed_box, cx
        return res

    @staticmethod
    def _descriptor(t):
        sb, T = t["seed_box"], t["T"]
        D = torch.cat([torch.stack([t["score"] / 10, t["EL"] / 64, t["ER"] / 64, torch.log(t["s"]),
                                    (t["xv"] - t["cx"]) / 32, (t["yv"] - sb[:, 1]) / 32], 1),
                       (T - sb) / 64,
                       torch.stack([t["valid"], (t["score"] > OPTS["score_thr"]).float()], 1)], 1)
        return D                                                                             # (B, 12, 28, 28)

    # ───────────────────────── 前向 ─────────────────────────
    def forward(self, x, band=None):
        assert not OPTS["trace_grad_A"], "trace_grad_A=True 没有实现"
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1))
        hm1 = self.heatmap_head(feat); wh1 = torch.sigmoid(self.wh_head(feat)); off1 = self.offset_head(feat)

        dt = x.device.type
        with torch.autocast(device_type=dt, enabled=False):
            t = self._trace(A.detach().float(), wh1.detach().float(), off1.detach().float())
            D = self._descriptor(t)
        P = self.bst_proj(feat)
        Z = torch.cat([P, D.to(P.dtype)], 1)
        hm2 = hm1 + self.bst_hm(Z)
        gl = self.bst_gate(Z)
        with torch.autocast(device_type=dt, enabled=False):
            o = OPTS
            g = t["valid"][:, None] * torch.sigmoid(o["w_s"] * (t["score"][:, None] - o["score_thr"]) + gl.float())
            if self.bst_force_gate is not None:
                g = torch.full_like(g, float(self.bst_force_gate))
            wh1f, off1f = wh1.float(), off1.float()
            G, S = bc.G_DET, bc.S_DET
            yi, xi = torch.meshgrid(torch.arange(G, device=x.device, dtype=torch.float32),
                                    torch.arange(G, device=x.device, dtype=torch.float32), indexing="ij")
            oc = off1f.clamp(-0.5, 0.5)           # 与解码一致的第 1 级框（不 detach：梯度经并集回到 wh1 / off1）
            cx = (xi + oc[:, :1]) * S; cy = (yi + oc[:, 1:]) * S
            w = wh1f[:, :1] * bc.IMG; h = wh1f[:, 1:] * bc.IMG
            T = t["T"]
            d1 = g[:, 0:1] * F.relu(cx - w / 2 - T[:, 0:1])     # 左边外扩量
            d2 = g[:, 1:2] * F.relu(cy - h / 2 - T[:, 1:2])     # 上
            d3 = g[:, 2:3] * F.relu(T[:, 2:3] - (cx + w / 2))   # 右
            d4 = g[:, 3:4] * F.relu(T[:, 3:4] - (cy + h / 2))   # 下
            # 并集框 = 第 1 级框按 d 外扩；写成残差，g = 0 时 wh2 / off2 与第 1 级逐位相同
            wh2 = wh1f + torch.cat([d1 + d3, d2 + d4], 1) / bc.IMG
            off2 = off1f + torch.cat([d3 - d1, d4 - d2], 1) / (2 * S)
        if self.training:
            self.aux = {"hm1": hm1, "wh1": wh1, "off1": off1, "g": g.detach(), "valid": t["valid"].detach()}
        return hm2, wh2, off2, a_logit


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(BSTNet, seed, use_attn=True, extra_prefixes=("bst_",), fuse="concat", init_seed=seed)


def extra_loss(model, b, arm):
    """第 1 级检测损失（fp32），让种子保持是一个正常的检测器；目标只来自 batch。"""
    a = model.aux
    hm1, wh1, off1 = a["hm1"].float(), a["wh1"].float(), a["off1"].float()
    det1 = tp.focal_weighted(hm1, b.hm, b.weight) + tb.masked_l1(wh1, b.wh, b.weight) + tb.masked_l1(off1, b.off, b.weight)
    pos = (b.weight > 0).float()
    npos = pos.sum().clamp(min=1.0)
    info = {"det1": det1.detach(),
            "valid_pos": (a["valid"][:, None] * pos).sum() / npos,
            "gate_pos": (a["g"].mean(1, keepdim=True) * pos).sum() / npos}
    return OPTS["lam_s1"] * det1, info
