"""实验 19 第 3 轮：逐实例监督——每条双曲线单独生成 Region（band 掩码 M_k）和 Geometry（到它自己中心线的距离场 D_k），
不做 OR 合并（methods/fpi224.py）。

网络 = fpr224（FPN 加 224 层，全图 Region Head 在 224×224 上输出、经 consume() 融合进检测通路，与第 2 轮相同）+ 实例分支（CondInst 式动态卷积）：
  - 掩码特征：P1（224×224，高分辨率细节）→ 3×3 → 1×1，8 通道；
  - 控制器：P8（28×28，自顶向下融合了 stride 16 / 32，大感受野）→ 3×3 → 1×1，每格 178 个参数 = 一个小网络
    （1×1 卷积 10→8→8→2，输入 = 8 通道掩码特征 + 相对实例中心的坐标 (x − c_x, y − c_y) / 64）；
  - 实例 k 的参数取自它中心所在的格（训练：真值框中心；推理：检测框中心），输出两张 224×224 的图：
        M̂_k = sigmoid(通道 0)：这条曲线的 band 区域；D̂_k = sigmoid(通道 1)：到这条曲线中心线的截断距离 / 32 px。
目标（每条曲线单独）：band arm：M_k = hbat.band_mask(这一条)，D_k = 到这一条 HBAT 中心线的距离；
                    boxmask arm：M_k = 填实的这一个框，D_k = 到这一个框反推的伪曲线（第 1 轮）的中心线的距离。
  band arm 只监督有 band 参数的目标（没有参数、只有框的目标不进实例损失）。
损失：L = L_det + 0.7 ·（BCE + Dice）(全图区域图) + 0.7 · 0.5 · 深监督 + 0.7 ·（BCE + Dice）(M̂_k, M_k) + 0.5 · L1(D̂_k, D_k)（全图平均，对实例平均）。
实例分支不进入检测通路；推理时网络输出与它无关（inst19.py 另做"用实例图定框"）。
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
from methods import _geo19 as g
from methods import _geo19b as gb

ARMS = ("band", "boxmask")
OPTS = dict(lam=0.7, side=0.5, lam_im=0.7, lam_id=0.5, tau=32.0, C=64, rel=64.0)
NP = 10 * 8 + 8 + 8 * 8 + 8 + 8 * 2 + 2       # 178


# ───────────────────────── 逐实例目标 ─────────────────────────
def _centerline_dist(c):
    free = np.ones((bc.IMG, bc.IMG), bool)
    xs = np.arange(c["xv"] - c["w"], c["xv"] + c["w"] + 0.25, 0.25)
    ys = g.curve_y(xs - c["xv"], c["yv"], c["s"])
    px, py = np.floor(xs).astype(int), np.floor(ys).astype(int)
    ok = (px >= 0) & (px < bc.IMG) & (py >= 0) & (py < bc.IMG)
    free[py[ok], px[ok]] = False
    tau = OPTS["tau"]
    if free.all():
        return None
    return (np.minimum(ndi.distance_transform_edt(free), tau) / tau).astype(np.float32)


def instances(stem, arm):
    """未翻转：[(box (4,) 输入坐标, M (224,224) float32, D (224,224) float32)]。"""
    key = ("inst", stem, arm)
    if key in g._STATE:
        return g._STATE[key]
    gt, ann = g._gt_and_ann()
    rec = gt[stem]
    W, H = rec["width"], rec["height"]
    sx, sy = bc.IMG / W, bc.IMG / H
    out = []
    if arm == "band":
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
            M = (m > 127).astype(np.float32)
            c = dict(xv=o["x_vertex"] * sx, yv=o["y_vertex"] * sy, s=o["slope"] * sy / sx, w=max(2.0, o["span"]) / 2.0 * sx)
            D = _centerline_dist(c)
            if M.sum() == 0 or D is None:
                continue
            box = np.array([bb["x1"] * sx, bb["y1"] * sy, (bb["x1"] + bb["width"]) * sx, (bb["y1"] + bb["height"]) * sy], np.float32)
            out.append((box, M, D))
    else:
        for x1, y1, x2, y2 in rec["boxes"]:
            box = np.array([x1 * sx, y1 * sy, x2 * sx, y2 * sy], np.float32)
            M = np.zeros((bc.IMG, bc.IMG), np.float32)
            M[int(math.floor(box[1])):int(math.ceil(box[3])), int(math.floor(box[0])):int(math.ceil(box[2]))] = 1.0
            D = _centerline_dist(g.box_to_curve(list(box)))
            if D is None:
                continue
            out.append((box, M, D))
    g._STATE[key] = out
    return out


def flip_flag(b, i, meta, arm):
    t = g.targets(meta["stem"], arm)
    hard = (b.band[i, 0] > 0.5).cpu().numpy()
    same, mirr = (hard == t["m56"]).all(), (hard == t["m56"][:, ::-1]).all()
    if same and mirr:
        return g.flipped_by_boxes(b, i, meta)
    if same or mirr:
        return bool(mirr and not same)
    raise RuntimeError(f"目标与 batch 里的掩码对不上：{meta['stem']}")


# ───────────────────────── 模型 ─────────────────────────
def rel_coords(cx, cy, dev):
    """(K,) 中心（输入坐标）→ (K, 2, 224, 224) 相对坐标 / rel。"""
    c = (torch.arange(bc.IMG, device=dev, dtype=torch.float32) + 0.5)
    rx = (c[None, None, :] - cx[:, None, None]) / OPTS["rel"]
    ry = (c[None, :, None] - cy[:, None, None]) / OPTS["rel"]
    return torch.stack([rx.expand(-1, bc.IMG, -1), ry.expand(-1, -1, bc.IMG)], 1)


def dyn_head(feat, params, rel):
    """feat (K, 8, H, W)，params (K, NP)，rel (K, 2, H, W) → (K, 2, H, W) logits。"""
    K, _, H, W = feat.shape
    x = torch.cat([feat, rel], 1).reshape(K, 10, H * W)
    p = params.float()
    i = 0
    for cin, cout, act in ((10, 8, True), (8, 8, True), (8, 2, False)):
        w = p[:, i:i + cin * cout].view(K, cout, cin); i += cin * cout
        bb = p[:, i:i + cout].view(K, cout, 1); i += cout
        x = torch.bmm(w, x.float()) + bb
        if act:
            x = F.relu(x)
    return x.view(K, 2, H, W)


class InstNet(gb.GeoNet2):
    DIST = False

    def __init__(self, use_attn=True, init_seed=0, **kw):
        super().__init__(use_attn=use_attn, init_seed=init_seed, **kw)
        C = OPTS["C"]
        self.g19_imask = nn.Sequential(gb._cbr(C, C), nn.Conv2d(C, 8, 1))
        self.g19_ctrl = nn.Sequential(gb._cbr(C, C), nn.Conv2d(C, NP, 1))
        nn.init.normal_(self.g19_ctrl[-1].weight, std=0.01)
        nn.init.zeros_(self.g19_ctrl[-1].bias)

    def forward(self, x, band=None):
        f1, x = self.down1(x)
        f2, x = self.down2(x)
        f3, x = self.down3(x)
        feat = self.bottleneck(x)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")  # noqa: E731
        c4 = self.g19_c4(F.max_pool2d(feat, 2))
        c5 = self.g19_c5(F.max_pool2d(c4, 2))
        L = self.g19_lat
        p32 = L[5](c5)
        p16 = L[4](c4) + up(p32)
        p8 = L[3](feat) + up(p16)
        p4 = L[2](f3) + up(p8)
        p2 = L[1](f2) + up(p4)
        p1 = L[0](f1) + up(p2)
        s1, s4, s8, s16 = (m(p) for m, p in zip(self.g19_smooth, (p1, p4, p8, p16)))
        a_logit = self.g19_region(s1)
        A = bc.consume(self, torch.sigmoid(a_logit), band)
        feat = self.fuse_conv(torch.cat([feat, F.avg_pool2d(A, A.shape[-1] // feat.shape[-1])], dim=1))
        self.inst_feat, self.inst_ctrl = self.g19_imask(s1), self.g19_ctrl(s8)       # (B, 8, 224, 224)，(B, NP, 28, 28)
        if self.training:
            self.aux["a_logit"] = a_logit
            self.aux["side"] = [h(p) for h, p in zip(self.g19_side, (s4, s8, s16))]
        out_logit = None if self.training else a_logit
        return self.heatmap_head(feat), torch.sigmoid(self.wh_head(feat)), self.offset_head(feat), out_logit

    def instance_maps(self, img_idx, cx, cy):
        """推理 / 训练共用：第 img_idx 张图、中心 (cx, cy)（输入坐标，(K,) 张量）→ (K, 2, 224, 224) logits。"""
        gx = (cx / bc.S_DET).floor().clamp(0, bc.G_DET - 1).long()
        gy = (cy / bc.S_DET).floor().clamp(0, bc.G_DET - 1).long()
        params = self.inst_ctrl[img_idx][:, gy, gx].t()                                # (K, NP)
        ccx, ccy = (gx.float() + 0.5) * bc.S_DET, (gy.float() + 0.5) * bc.S_DET            # 用格中心，训练和推理一致
        feat = self.inst_feat[img_idx:img_idx + 1].expand(len(cx), -1, -1, -1)
        return dyn_head(feat, params, rel_coords(ccx, ccy, feat.device))


def extra_loss(model, b, arm):
    T = gb.batch_targets2(b, arm)
    reg = tb.attn_loss_abs(model.aux["a_logit"].float(), T["t224"])
    side = sum(tb.attn_loss_abs(s.float(), T[k]) for s, k in zip(model.aux["side"], ("s56", "s28", "s14"))) / 3.0
    total = OPTS["lam"] * (reg + OPTS["side"] * side)
    logits, Ms, Ds = [], [], []
    for i, meta in enumerate(b.metas):
        inst = instances(meta["stem"], arm)
        if not inst:
            continue
        fl = flip_flag(b, i, meta, arm)
        boxes = np.stack([x[0] for x in inst])
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        if fl:
            cx = bc.IMG - cx
        dev = b.band.device
        logits.append(model.instance_maps(i, torch.from_numpy(cx).to(dev), torch.from_numpy(cy).to(dev)))
        fm = (lambda a: np.ascontiguousarray(a[..., ::-1])) if fl else (lambda a: a)
        Ms.append(torch.from_numpy(np.stack([fm(x[1]) for x in inst])).to(dev))
        Ds.append(torch.from_numpy(np.stack([fm(x[2]) for x in inst])).to(dev))
    info = dict(att224=reg.detach(), att_side=side.detach())
    if logits:
        lg = torch.cat(logits)
        M, D = torch.cat(Ms)[:, None], torch.cat(Ds)[:, None]
        lm = tb.attn_loss_abs(lg[:, :1], M)
        ld = (torch.sigmoid(lg[:, 1:2]) - D).abs().mean()
        total = total + OPTS["lam_im"] * lm + OPTS["lam_id"] * ld
        info.update(inst_mask=lm.detach(), inst_dist=ld.detach(), n_inst=float(len(lg)))
    return total, info


def build(arm, seed):
    assert arm in ARMS, arm
    return bc.paired(InstNet, seed, use_attn=True, extra_prefixes=("g19_",), init_seed=seed)
