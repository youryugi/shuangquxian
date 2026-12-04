"""实验 19 第 7 轮：band ↔ 框一一对应的特征路由（methods/bcr.py）。

第 5 轮的问题：方向 / 同实例的局部联结（±16 px）算出来了，但检测在框中心那一格做决定，框中心一般不在 band 上——
网络推理时换掉方向 / 亲和度 / A，F1 都不变。这一轮把每条双曲线自己的 band 特征直接送到它自己的框中心。

网络 = 论文原方法 orig（注意力头 A，56×56，并集 band 监督；concat 融合）+：
  - 几何头 g19_geo（f3 → 3×3 → 3×3 → 1×1，5 通道）：(cx, cy) = 到**自己那个框中心**的偏移 / 32 px，log slope，切线 (tx, ty)；
    归属用一一对应：band arm = 每条有参数的 HBAT 曲线和由它推出的 GT 框（hbat.hyperbola_to_bbox）是一对，band 格归给覆盖它最多的那条曲线的掩码；
    boxmask arm = 框格归给包含它的最小框，切线用框反推的伪曲线。
  - 方向联结（第 5 轮 dga：只按预测切线方向沿 8 个方向 ±4 格聚合 A ⊙ proj(f3)）得到 R；
  - 路由：每个 56×56 格 q 按自己的投票落点 c_q（格中心 + 预测偏移）把 R(q) 用高斯核（σ = 8 px = 1 检测格）送到 28×28 检测格 g：
        N(g) = Σ_q A(q) K(c_q, g)，S(g) = Σ_q A(q) K(c_q, g) R(q)，F_r = S / (N + 1e-3)
    一次 bmm（确定性、对 A / 偏移 / R 都可导）；[F_r, log1p(N)] → g19_inj（1×1，65→256，零初始化）加到融合后的检测特征上。
推理消融：model.route_override = "self"（每格投给自己 = 没有路由）；attn_override 同 ba_common。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import _geo19 as g
from methods import _geo19e as ge

ARMS = ("band", "boxmask")
OPTS = dict(lam_geo=0.5, C=64, sigma=8.0, off_scale=32.0)


def targets_bc(stem, arm):
    """未翻转：m56、geo (5, 56, 56) = [到自己框中心的偏移 / 32, log slope, 切线]、valid (56, 56)。"""
    key = ("bcr", stem, arm)
    if key in g._STATE:
        return g._STATE[key]
    base = g.targets(stem, arm)
    m56 = base["m56"]
    geo = np.zeros((5, 56, 56), np.float32)
    valid = np.zeros((56, 56), bool)
    gt, ann = g._gt_and_ann()
    rec = gt[stem]
    W, H = rec["width"], rec["height"]
    sx, sy = bc.IMG / W, bc.IMG / H
    ys, xs = np.nonzero(m56)
    cx, cy = (xs + 0.5) * 4.0, (ys + 0.5) * 4.0
    if arm == "band":
        objs = []
        for o in ann.get(rec["band_key"], []) if rec.get("band_key") else []:
            o = g.hbat.normalize_obj(o)
            if not g.hbat.has_band(o):
                continue
            bb = g.hbat.hyperbola_to_bbox(o, (W, H))
            if bb is None:
                continue
            m = np.asarray(g.hbat.band_mask(o, (W, H)))
            if (W, H) != (bc.IMG, bc.IMG):
                m = cv2.resize(m, (bc.IMG, bc.IMG), interpolation=cv2.INTER_NEAREST)
            cov = cv2.resize((m > 127).astype(np.float32), (56, 56), interpolation=cv2.INTER_AREA)
            box = ((bb["x1"] + bb["width"] / 2) * sx, (bb["y1"] + bb["height"] / 2) * sy)
            c = dict(xv=o["x_vertex"] * sx, yv=o["y_vertex"] * sy, s=o["slope"] * sy / sx)
            objs.append((cov, box, c))
        if objs and len(ys):
            covs = np.stack([x[0][ys, xs] for x in objs])
            own = covs.argmax(0)
            ok = covs.max(0) > 0
    else:
        bb = np.array(rec["boxes"], float).reshape(-1, 4) * [sx, sy, sx, sy]
        objs = []
        for b in bb:
            pc = g.box_to_curve(list(b))
            objs.append((None, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), dict(xv=pc["xv"], yv=pc["yv"], s=pc["s"])))
        if objs and len(ys):
            area = (bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1])
            own = np.full(len(ys), -1)
            for k in np.argsort(-area):
                inside = (cx >= bb[k, 0] - 2) & (cx <= bb[k, 2] + 2) & (cy >= bb[k, 1] - 2) & (cy <= bb[k, 3] + 2)
                own[inside] = k
            ok = own >= 0
            own = np.maximum(own, 0)
    if objs and len(ys):
        for i in np.nonzero(ok)[0]:
            _, (bx, by), c = objs[own[i]]
            tg = np.array([1.0, g.curve_dydx(cx[i] - c["xv"], c["yv"], c["s"])]); tg /= np.linalg.norm(tg)
            geo[:, ys[i], xs[i]] = [(bx - cx[i]) / OPTS["off_scale"], (by - cy[i]) / OPTS["off_scale"],
                                    math.log(max(c["s"], 1e-2)), tg[0], tg[1]]
            valid[ys[i], xs[i]] = True
    t = dict(m56=m56, geo=geo, valid=valid)
    g._STATE[key] = t
    return t


def batch_targets_bc(b, arm):
    hard = (b.band[:, 0] > 0.5).cpu().numpy()
    G, V = [], []
    for i, meta in enumerate(b.metas):
        t = targets_bc(meta["stem"], arm)
        same, mirr = (hard[i] == t["m56"]).all(), (hard[i] == t["m56"][:, ::-1]).all()
        if same and mirr:
            fl = g.flipped_by_boxes(b, i, meta)
        elif same or mirr:
            fl = bool(mirr and not same)
        else:
            raise RuntimeError(f"目标与 batch 里的掩码对不上：{meta['stem']}")
        G.append(g.flip_geo(t["geo"]) if fl else t["geo"])
        V.append(np.ascontiguousarray(t["valid"][:, ::-1]) if fl else t["valid"])
    dev = b.band.device
    return torch.from_numpy(np.stack(G)).to(dev), torch.from_numpy(np.stack(V).astype(np.float32)).to(dev).unsqueeze(1)


class BCRNet(ge.LinkNet):
    DIR, VOTE = True, False

    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)
        C = ge.OPTS["C"]
        self.g19_inj = nn.Conv2d(C + 1, tb.BASE_CH * 8, 1)          # 覆盖 LinkNet 的（输入多 1 通道：log1p(N)）
        nn.init.zeros_(self.g19_inj.weight); nn.init.zeros_(self.g19_inj.bias)
        self.route_override = None

    def route(self, R, A, geo):
        Bn, C, H, W = R.shape
        cell = (torch.arange(H, device=R.device, dtype=torch.float32) + 0.5) * bc.S_ATT
        if self.route_override == "self":
            px = cell[None, None, :].expand(Bn, H, W); py = cell[None, :, None].expand(Bn, H, W)
        else:
            px = cell[None, None, :] + geo[:, 0].float() * OPTS["off_scale"]
            py = cell[None, :, None] + geo[:, 1].float() * OPTS["off_scale"]
        gc = (torch.arange(bc.G_DET, device=R.device, dtype=torch.float32) + 0.5) * bc.S_DET
        s2 = 2 * OPTS["sigma"] ** 2
        kx = torch.exp(-(px.reshape(Bn, -1, 1) - gc[None, None]) ** 2 / s2)         # (B, Q, 28)
        ky = torch.exp(-(py.reshape(Bn, -1, 1) - gc[None, None]) ** 2 / s2)
        Wq = (ky[:, :, :, None] * kx[:, :, None, :]).reshape(Bn, H * W, -1) * A.reshape(Bn, -1, 1)   # (B, Q, 784)
        S = torch.bmm(Wq.transpose(1, 2), R.reshape(Bn, C, -1).transpose(1, 2))     # (B, 784, C)
        N = Wq.sum(1)                                                                 # (B, 784)
        Fr = (S / (N[..., None] + 1e-3)).transpose(1, 2).reshape(Bn, C, bc.G_DET, bc.G_DET)
        return torch.cat([Fr, torch.log1p(N).reshape(Bn, 1, bc.G_DET, bc.G_DET)], 1)

    def forward(self, x, band=None):
        _, x = self.down1(x); _, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        a_logit = self.attn_head(f3)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        geo = self.g19_geo(f3)
        Af = A.float()
        Rl = self.link(self.g19_proj(f3).float(), Af, geo)
        Rt = self.route(Rl, Af, geo)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, 2)], dim=1)) + self.g19_inj(Rt.to(feat.dtype))
        if self.training:
            self.aux["geo"] = geo
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), a_logit


def extra_loss(model, b, arm):
    G, V = batch_targets_bc(b, arm)
    lo, ls, lt = g.geo_loss(model.aux["geo"], G, V)
    return OPTS["lam_geo"] * (lo + ls + lt), dict(geo_off=lo.detach(), geo_slope=ls.detach(), geo_tan=lt.detach())


build = ge.make_build(BCRNet)
