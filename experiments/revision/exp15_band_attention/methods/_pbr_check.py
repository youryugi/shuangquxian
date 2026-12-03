"""pbr.py 的数值检查（在 exp15 目录下：python -m methods._pbr_check [--out x.json] [--skip-train]）。

  1 均匀图 → 读图器输入逐位为 0（随机常数、bf16 量化的常数、模型里 uniform / zero 消融时读图器真正收到的输入）
  2 flank="raw" 时 r(i, j) = ½·(R_bst[2i, j] + R_bst[2i+1, j])（R_bst 按 bst._trace 的写法重算）；算子上下翻转对称；gradcheck
  3 HBAT 细 band（y = yv·sqrt(1 + (s(x − xv)/yv)²)，hbat.band_mask 渲染，224 → 56 面积插值后 0.5 二值化，与数据集相同）沿曲线为正
  4 填实框：脊的最大值 / 总量随框高的变化，"像脊"的框高阈值（框在图中间 / 贴上边 / 贴下边），flank = blur / raw
  5 真实数据（ds2 f0、ds1old f0 全部 split）：框高分布、框图 / band 图的脊
  6 教师扰动与脊变换的交互：map 域（规格原文 r(corrupt(GT))）与 ridge 域（corrupt(r(GT))）在"非脊框"上长出来的脊，逐步统计；
    学生图取 pbt boxmask / band arm f0 seed 0 的预测注意力图（没有权重就只用全 0）
  7 pbr_identity = True 时一个完整训练步（前向、extra_loss、反传）与 pbt 逐位相同；初始化与 pbt 相同；同一步跑两次逐位相同
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import ba_common as bc
import train_basic as tb
import train_nl as nl
import train_pos as tp

from . import bst, pbr, pbt

REPO = bc.REV.parent.parent
sys.path.insert(0, str(REPO / "tools" / "annotation"))
import hbat  # noqa: E402

OUT = {}


def to56(m224):
    """224×224 0/1 → 56×56（面积插值 + 0.5 二值化，与 train_basic.encode 相同）。"""
    m = cv2.resize(m224.astype(np.float32), (56, 56), interpolation=cv2.INTER_AREA)
    return (m > 0.5).astype(np.float32)


def rin_o(x):
    return pbr.ridge_input(x, pbr.OPTS["flank"])


def rin(m, flank="blur"):
    return pbr.ridge_input(torch.as_tensor(m, dtype=torch.float32).reshape(-1, 1, 56, 56), flank)


# ───────────────────────── 1 均匀图 ─────────────────────────
def check_uniform():
    g = torch.Generator().manual_seed(0)
    c = torch.rand(4096, generator=g)
    c = torch.cat([c, c * 1e-3, 1 - c * 1e-6, c.to(torch.bfloat16).float(), torch.tensor([0.0, 1.0, 0.5, 1 - 2 ** -24])])
    M = c[:, None, None, None].expand(-1, 1, 56, 56).contiguous()
    out = {}
    for fl in ("blur", "max", "raw"):
        r = pbr.ridge_contrast(M, fl)
        out[fl] = dict(n=len(c), max_abs_r=float(r.abs().max()), nonzero_input=int((pbr.ridge_input(M, fl) != 0).sum()))
    # bf16 输入（模型里 sigmoid 在 autocast 下是 bf16）
    Mb = c.to(torch.bfloat16)[:, None, None, None].expand(-1, 1, 56, 56).contiguous()
    out["bf16_nonzero_input"] = int((pbr.ridge_input(Mb) != 0).sum())
    # 模型里：uniform / zero 消融时读图器真正收到的输入
    torch.manual_seed(0)
    model = pbr.build("band", 0).eval()
    seen = []
    h = model.pbt_reader.register_forward_hook(lambda mod, inp, o: seen.append(inp[0].detach()))
    x = torch.rand(3, 1, 224, 224, device=tb.device)
    with torch.no_grad():
        for mode in ("uniform", "zero"):
            model.attn_override = mode
            model(x)
            out[f"model_{mode}_max_abs_input"] = float(seen[-1].abs().max())
        model.attn_override = None
        model(x)
        out["model_normal_max_input"] = float(seen[-1].max())
    h.remove()
    OUT["1_uniform"] = out
    print("[1] 均匀图：", json.dumps(out))
    assert all(out[f]["nonzero_input"] == 0 for f in ("blur", "max", "raw")) and out["bf16_nonzero_input"] == 0
    assert out["model_uniform_max_abs_input"] == 0.0 and out["model_zero_max_abs_input"] == 0.0


# ───────────────────────── 2 与 bst 的等价、对称、可导 ─────────────────────────
def bst_R(A):
    """按 bst._trace 重算脊对比表 R (B, 112, 56)：q = floor(Y/2) 半行。"""
    A = A[:, 0]
    Ab = bst._blur(A)
    Ga, nq = 56, 112
    q = torch.arange(nq)
    r_on = q // 2
    r_up = torch.div(q - 9, 2, rounding_mode="floor").clamp(0, Ga - 1)
    r_dn = torch.div(q + 9, 2, rounding_mode="floor").clamp(0, Ga - 1)
    return Ab[:, r_on] - torch.maximum(A[:, r_up], A[:, r_dn])


def check_bst_equiv():
    g = torch.Generator().manual_seed(1)
    A = torch.rand(16, 1, 56, 56, generator=g, dtype=torch.float64)
    A2 = (torch.rand(16, 1, 56, 56, generator=g) > 0.7).double()          # 0/1 图（框 / band 一类）
    out = {}
    for name, X in (("rand", A), ("binary", A2)):
        R = bst_R(X)
        mean_half = 0.5 * (R[:, 0::2] + R[:, 1::2])
        r = pbr.ridge_contrast(X, "raw")[:, 0]
        out[name] = float((r - mean_half).abs().max())
    # 上下翻转对称：r(flip(A)) = flip(r(A))；左右翻转同样
    X = A.float()
    out["vflip_max_diff"] = float((pbr.ridge_contrast(X.flip(-2)) - pbr.ridge_contrast(X).flip(-2)).abs().max())
    out["hflip_max_diff"] = float((pbr.ridge_contrast(X.flip(-1)) - pbr.ridge_contrast(X).flip(-1)).abs().max())
    # gradcheck（float64，随机图上没有并列）
    Xg = torch.rand(1, 1, 56, 56, generator=g, dtype=torch.float64, requires_grad=True)
    out["gradcheck_blur"] = bool(torch.autograd.gradcheck(lambda t: pbr.ridge_contrast(t, "blur"), (Xg,), eps=1e-6, atol=1e-5))
    out["gradcheck_raw"] = bool(torch.autograd.gradcheck(lambda t: pbr.ridge_contrast(t, "raw"), (Xg,), eps=1e-6, atol=1e-5))
    OUT["2_bst_equiv"] = out
    print("[2] 与 bst 的半行平均等价 / 对称 / gradcheck：", json.dumps(out))
    assert out["rand"] < 1e-12 and out["binary"] < 1e-12 and out["vflip_max_diff"] == 0 and out["hflip_max_diff"] == 0


# ───────────────────────── 3 HBAT 细 band ─────────────────────────
def render_band(xv, yv, s, span, th):
    obj = dict(x_vertex=xv, y_vertex=yv, slope=s, span=span, thickness=th, tail=0.0, label="hyperbola")
    m = (np.asarray(hbat.band_mask(obj, (224, 224))) > 127).astype(np.float32)
    return m


def band_stats(th, flank):
    rows = []
    for yv in (20.0, 50.0, 90.0, 140.0):
        for s in (0.8, 1.5, 2.5, 4.0, 6.0):
            for span in (60.0, 120.0, 200.0):
                m224 = render_band(112.0, yv, s, span, th)
                m = to56(m224)
                if m.sum() == 0:
                    continue
                r = rin(m, flank)[0, 0].numpy()
                on = m > 0
                cols = np.where(on.any(0))[0]
                col_cov = np.mean([(r[on[:, j], j] > 0).any() for j in cols])
                # 陡的一段：中心线局部斜率 |dy/dx| > 1 的列
                xc = (cols + 0.5) * 4.0
                dydx = np.abs(s * s * (xc - 112.0) / np.sqrt(yv ** 2 + (s * (xc - 112.0)) ** 2))
                steep = cols[dydx > 1.0]
                steep_cov = np.mean([(r[on[:, j], j] > 0).any() for j in steep]) if len(steep) else float("nan")
                rows.append(dict(yv=yv, s=s, span=span, cells=int(on.sum()), cell_pos=float((r[on] > 0).mean()),
                                 cell_ge25=float((r[on] >= 0.25).mean()), mean_on=float(r[on].mean()),
                                 col_cov=float(col_cov), steep_col_cov=float(steep_cov),
                                 off_mass_frac=float(r[~on].sum() / max(r.sum(), 1e-9))))
    return rows


def check_bands():
    out = {}
    for fl in ("blur", "max", "raw"):
        for th in (12.0, 14.0, 20.0, 24.0):
            rows = band_stats(th, fl)
            f = lambda k: [x[k] for x in rows if not math.isnan(x[k])]  # noqa: E731
            out[f"{fl}_th{int(th)}"] = dict(n=len(rows), cell_pos_min=min(f("cell_pos")), cell_pos_mean=float(np.mean(f("cell_pos"))),
                                             cell_ge25_mean=float(np.mean(f("cell_ge25"))), mean_on=float(np.mean(f("mean_on"))),
                                             col_cov_min=min(f("col_cov")), col_cov_mean=float(np.mean(f("col_cov"))),
                                             steep_col_cov_min=min(f("steep_col_cov")),
                                             steep_col_cov_mean=float(np.mean(f("steep_col_cov"))),
                                             off_mass_frac_mean=float(np.mean(f("off_mass_frac"))))
            if fl == "blur" and th == 12.0:
                worst = sorted(rows, key=lambda x: x["col_cov"])[:3]
                out["blur_th12_worst"] = worst
    OUT["3_bands"] = out
    print("[3] HBAT 细 band（每个设置 60 条曲线：yv × 斜率 × span）：")
    for k, v in out.items():
        print("   ", k, json.dumps(v))


# ───────────────────────── 4 填实框 ─────────────────────────
def check_boxes():
    out = {}
    for fl in ("blur", "max", "raw"):
        res = {}
        for where in ("mid", "top", "bottom"):
            for wpx in (24.0, 64.0, 160.0):
                for H in range(4, 82, 2):
                    for frac in (0.0, 0.5):          # 框上沿与格边对齐 / 差半格
                        y1 = {"mid": 80.0 + 2 * frac, "top": 0.0, "bottom": 224.0 - H}[where]
                        box = torch.tensor([[112 - wpx / 2, y1, 112 + wpx / 2, y1 + H]])
                        m = bc.box_masks(box, 56, 4.0)[0]
                        if m.sum() == 0:
                            continue
                        r = pbr.ridge_input(m[None, None], fl)[0, 0]
                        key = (where, wpx, H)
                        mx, ms_ = float(r.max()), float(r.sum())
                        old = res.get(key)
                        if old is None or mx > old[0]:
                            res[key] = (mx, ms_, int(m.sum(0).max()))
        summ = {}
        for where in ("mid", "top", "bottom"):
            for wpx in (24.0, 64.0, 160.0):
                hs = [H for (w_, ww, H), v in res.items() if w_ == where and ww == wpx and v[0] > 1e-6]
                summ[f"{where}_w{int(wpx)}"] = dict(max_ridge_H_px=max(hs) if hs else None,
                                                     max_ridge_cells=max(v[2] for (w_, ww, H), v in res.items()
                                                                         if w_ == where and ww == wpx and v[0] > 1e-6) if hs else None)
        tall = {f"H{H}": round(res[("mid", 64.0, H)][0], 4) for H in (20, 24, 28, 32, 36, 40, 48, 60, 80)}
        out[fl] = dict(threshold=summ, max_relu_r_mid_w64=tall,
                       mass_mid_w64={f"H{H}": round(res[("mid", 64.0, H)][1], 3) for H in (20, 24, 28, 32, 36, 40, 60, 80)})
    OUT["4_boxes"] = out
    print("[4] 填实框（max relu(r) > 1e-6 的最大框高，像素；cells = 掩码在 56 格上的行数）：")
    for k, v in out.items():
        print("   ", k, json.dumps(v))


# ───────────────────────── 5 / 6 真实数据 ─────────────────────────
def load_split(name, phase, mask_dir):
    d = bc.REV / "shared" / "datasets" / f"{name}_f0_s100_hbatbox"
    man = json.load(open(d / "manifest.json", encoding="utf-8"))
    if man.get("dataset") == "ds2":
        ann = json.load(open(man["hbat_json"], encoding="utf-8"))
        return nl.AffDataset(d, phase, "center", ann, mask_dir)
    return tb.PreparedDataset(d, phase, mask_dir)


def get_items(name, phases=("train", "val", "test")):
    items = []
    for ph in phases:
        dbox, dband = load_split(name, ph, "masks_box"), load_split(name, ph, "masks_band")
        for i in range(len(dbox)):
            img, hm, wh, off, w, box, meta = dbox[i]
            band = dband[i][5]
            boxes = bc.boxes_from_targets(wh[None], off[None], w[None])[0]
            items.append(dict(phase=ph, img=img, box=box, band=band, boxes=boxes, stem=meta["stem"]))
    return items


def check_real(items_by):
    out = {}
    for name, items in items_by.items():
        H = torch.cat([it["boxes"][:, 3] - it["boxes"][:, 1] for it in items]).numpy()
        o = dict(n_img=len(items), n_box=int(len(H)),
                 box_H_px_quantiles={q: round(float(np.quantile(H, q)), 1) for q in (0.05, 0.1, 0.25, 0.5, 0.75)},
                 frac_box_H_le={h: round(float((H <= h).mean()), 4) for h in (24, 28, 32, 36, 40, 48)})
        boxg = torch.stack([it["box"] for it in items]); bandg = torch.stack([it["band"] for it in items])
        for fl in ("blur", "max", "raw"):
            rb, rn = pbr.ridge_input(boxg, fl)[:, 0], pbr.ridge_input(bandg, fl)[:, 0]
            per_box = []
            for i, it in enumerate(items):
                for bx in it["boxes"]:
                    reg = bc.box_masks(bx[None], 56, 4.0, dilate=4.0)[0] > 0
                    inside = bc.box_masks(bx[None], 56, 4.0)[0] > 0
                    per_box.append((float(bx[3] - bx[1]), float(rb[i][reg].max()), float(rb[i][inside].sum())))
            hb = np.array([p[0] for p in per_box]); mb = np.array([p[1] for p in per_box])
            on = bandg[:, 0] > 0
            o[fl] = dict(frac_boxes_ridge_like=round(float((mb > 1e-6).mean()), 4), frac_boxes_ridge_ge_025=round(float((mb >= 0.25).mean()), 4),
                         ridge_like_H_q90=round(float(np.quantile(hb[mb > 1e-6], 0.9)), 1) if (mb > 1e-6).any() else None,
                         mass_box_over_band=round(float(rb.sum() / rn.sum()), 4),
                         band_cell_pos=round(float((rn[on] > 0).float().mean()), 4), band_cell_ge25=round(float((rn[on] >= 0.25).float().mean()), 4),
                         band_mean_on=round(float(rn[on].mean()), 4), band_off_mass_frac=round(float(rn[~on].sum() / rn.sum()), 4))
        out[name] = o
    OUT["5_real"] = out
    print("[5] 真实数据（f0 全部 split；框 = HBAT 框，像素在 224 输入上；ridge_like = 框 ±1 格内 relu(r) > 0）：")
    for k, v in out.items():
        print("   ", k, json.dumps(v))


def student_maps(name, arm, items):
    p = bc.HERE / "runs" / name / f"{'c' if name == 'ds2' else 'd1old'}_ba_pbt_{arm}" / "f0_seed0" / "final.pth"
    if not p.exists():
        return None
    model = pbt.build(arm, 0)
    model.load_state_dict(torch.load(p, map_location=tb.device))
    model.eval()
    maps = []
    with torch.no_grad():
        for it in items:
            _, _, _, a = model(it["img"][None].to(tb.device))
            maps.append(torch.sigmoid(a).float().cpu()[0])
    return maps


def check_corrupt(items_by, K=16):
    """非脊框（干净框图在框 ±1 格内脊为 0）上，教师输入在框 ±1 格内的最大值：长出来的脊（±1 格在 GT 5×5 膨胀的剔除区之内）。
    map 域 = 规格原文的 r(corrupt(GT, m_s))，ridge 域 = pbr 的 corrupt_r(r(GT), r(m_s), GT)。逐步：只开一步（模糊始终在）。"""
    o0 = dict(pbr.OPTS)
    steps = {"blur_only": dict(thick=0, max_stripes=0, shift=0, amp_lo=1.0, p_clutter=0.0),
             "thick": dict(max_stripes=0, shift=0, amp_lo=1.0, p_clutter=0.0),
             "stripes": dict(thick=0, shift=0, amp_lo=1.0, p_clutter=0.0),
             "shift": dict(thick=0, max_stripes=0, amp_lo=1.0, p_clutter=0.0),
             "amp": dict(thick=0, max_stripes=0, shift=0, p_clutter=0.0),
             "clutter_p1": dict(thick=0, max_stripes=0, shift=0, amp_lo=1.0, p_clutter=1.0),
             "all (OPTS)": dict()}
    out = {}
    for name, items in items_by.items():
        ms_box = student_maps(name, "boxmask", items)
        ms_band = student_maps(name, "band", items)
        boxg = torch.stack([it["box"] for it in items])
        clean = rin_o(boxg)
        regs, idx = [], []
        for i, it in enumerate(items):
            for bx in it["boxes"]:
                reg = bc.box_masks(bx[None], 56, 4.0, dilate=4.0)[0]
                if float((clean[i, 0] * reg).max()) > 1e-6:
                    continue                       # 本来就像脊的细框：不计
                regs.append(reg); idx.append(i)
        regs, idx = torch.stack(regs), torch.tensor(idx)
        for arm in ("boxmask", "band"):
            ms_list = ms_box if arm == "boxmask" else ms_band
            gts = boxg if arm == "boxmask" else torch.stack([it["band"] for it in items])
            for src in ("zeros", "pbt_student"):
                if src == "pbt_student" and ms_list is None:
                    continue
                mss = torch.stack(ms_list) if src == "pbt_student" else torch.zeros_like(gts)
                for sname, ov in steps.items():
                    o = dict(o0, **ov)
                    res = {}
                    for dom in ("map", "ridge"):
                        gen = torch.Generator().manual_seed(123)
                        created, band_keep, mass = [], [], []
                        for _ in range(K):
                            if dom == "map":
                                T = rin_o(pbr.corrupt_r(gts, mss, gts, gen, o))
                            else:
                                T = pbr.corrupt_r(rin_o(gts), rin_o(mss), gts, gen, o)
                            mass.append(float(T.sum() / len(items)))
                            if arm == "boxmask":
                                created.append((T[idx, 0] * regs).amax((1, 2)))
                            else:
                                on = gts[:, 0] > 0
                                band_keep.append(float((T[:, 0][on] > 0.05).float().mean()))
                        if arm == "boxmask":
                            c = torch.cat(created).numpy()
                            res[dom] = dict(frac_created_gt_005=round(float((c > 0.05).mean()), 4),
                                            frac_created_gt_025=round(float((c > 0.25).mean()), 4), mean_max=round(float(c.mean()), 4),
                                            mass_per_img=round(float(np.mean(mass)), 3))
                        else:
                            res[dom] = dict(band_cells_input_gt_005=round(float(np.mean(band_keep)), 4),
                                            mass_per_img=round(float(np.mean(mass)), 3))
                    out[f"{name}/{arm}/{src}/{sname}"] = res
        out[f"{name}/n_nonridge_boxes"] = int(len(idx))
    OUT["6_corrupt"] = out
    print("[6] 教师扰动 × 脊变换（boxmask：非脊框 ±1 格内长出来的脊，按（框, 抽样）计；band：band 格上输入 > 0.05 的比例）：")
    for k, v in out.items():
        print("   ", k, json.dumps(v))


# ───────────────────────── 7 与 pbt 逐位相同（identity）、确定性 ─────────────────────────
def train_step(M, model, batch, arm):
    img, hm, wh, off, weight, band, metas = batch
    model.train(); model.aux = {}
    with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
        hm_logit, wh_p, off_p, a_logit = model(img, band)
        loss = tp.focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
        if arm != "unsup":
            loss = loss + 0.7 * tb.attn_loss_abs(a_logit, band)
    xl, info = M.extra_loss(model, bc.Batch(img, hm, wh, off, weight, band, list(metas)), arm)
    loss = loss + xl
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}
    return loss.item(), {k: float(v) for k, v in info.items()}, grads


def check_identity():
    tb.set_seed(0)
    d = bc.REV / "shared" / "datasets" / "ds2_f0_s100_hbatbox"
    ds = load_split("ds2", "train", "masks_band")
    batch = tb.collate([ds.encode(i, flip=(i % 2 == 1)) for i in range(8)])
    batch = [t.to(tb.device) if torch.is_tensor(t) else t for t in batch]
    out = {}
    for arm in ("band", "boxmask", "unsup"):
        b = list(batch)
        if arm == "unsup":
            b[5] = torch.zeros_like(b[5])
        elif arm == "boxmask":
            dsb = load_split("ds2", "train", "masks_box")
            bb = tb.collate([dsb.encode(i, flip=(i % 2 == 1)) for i in range(8)])
            b[5] = bb[5].to(tb.device)
        m_t = pbt.build(arm, 0)
        m_r = pbr.build(arm, 0)
        sd_t, sd_r = m_t.state_dict(), m_r.state_dict()
        init_same = sd_t.keys() == sd_r.keys() and all(torch.equal(sd_t[k], sd_r[k]) for k in sd_t)
        m_r.pbr_identity = True
        lt, it_, gt_ = train_step(pbt, m_t, b, arm)
        lr, ir, gr = train_step(pbr, m_r, b, arm)
        ident = lt == lr and gt_.keys() == gr.keys() and all(torch.equal(gt_[k], gr[k]) for k in gt_)
        # 脊变换打开：同一步跑两次（新建模型）逐位相同；与 pbt 不同
        r1 = train_step(pbr, pbr.build(arm, 0), b, arm)
        r2 = train_step(pbr, pbr.build(arm, 0), b, arm)
        det = r1[0] == r2[0] and all(torch.equal(r1[2][k], r2[2][k]) for k in r1[2])
        out[arm] = dict(init_same_as_pbt=bool(init_same), identity_loss=(lt, lr), identity_bitwise=bool(ident),
                        ridge_on_loss=r1[0], ridge_on_info=r1[1], ridge_on_deterministic=bool(det),
                        attn_head_grad_norm_ridge=float(torch.sqrt(sum((v.float() ** 2).sum() for k, v in r1[2].items()
                                                                      if k.startswith("attn_head.")))))
    OUT["7_identity"] = out
    print("[7] identity ≡ pbt / 初始化 / 确定性：")
    for k, v in out.items():
        print("   ", k, json.dumps(v))
    assert all(v["init_same_as_pbt"] and v["identity_bitwise"] and v["ridge_on_deterministic"] for v in out.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--K", type=int, default=16)
    a = ap.parse_args()
    check_uniform()
    check_bst_equiv()
    check_bands()
    check_boxes()
    items_by = {n: get_items(n) for n in ("ds2", "ds1old")}
    check_real(items_by)
    check_corrupt({n: [it for it in v if it["phase"] == "train"] for n, v in items_by.items()}, K=a.K)
    if not a.skip_train:
        check_identity()
    if a.out:
        json.dump(OUT, open(a.out, "w"), ensure_ascii=False, indent=1, default=str)
    print("ALL CHECKS DONE")


if __name__ == "__main__":
    main()
