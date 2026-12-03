"""fit_hyperbola.fit_image 的 GPU 版：同样的规则、同样的输出，批量在 GPU 上给全部候选曲线打分。

    import fit_gpu
    out = fit_gpu.fit_images([(dets, band, scale, s_min), ...])   # 每张图一个 dict，与 fh.fit_image 的返回相同
    out = fit_gpu.fit_image(dets, band, scale, s_min)               # 单张图

做法（与 fit_hyperbola.fit_seed 一一对应）：
  1. CPU 上按 fit_seed 的原样算 band 的水平膨胀 bg、竖直边缘距离 dv、每个检测的顶点 x / y 网格（同样的代码行）。
  2. GPU 上：全部检测 × 顶点 x × (顶点 y, slope) × 从顶点向右 / 向左的列，一次算出曲线的 y（float64，运算顺序与 numpy 相同），
     取整（四舍六入五成双，同 np.rint），到 bg / dv 上取值，用 cumprod 求"连续被支持的一段"（同 _runs），得到每条候选曲线的
     得分和被支持的列数。
  3. 选曲线：每个顶点 x 取得分最大的候选（并列取最前面的，同 np.argmax）；再按 fit_seed 的循环规则
     （顶点 x 从小到大、被支持列数 > 0、得分严格更大才替换）= 合格的顶点 x 里得分最大的第一个。
  4. 选中的那一条在 CPU 上用 fit_seed 的原代码重算一遍（只算 1 条），再做两端收回、量厚度、算上下边——
     所以输出的每个数都由 numpy 原代码算出，GPU 只负责"选哪一条"。

逐位相同的前提：得分在 GPU 和 numpy 上相同。dv 是整数（封顶 DV_CAP × q，q = W / 224 = 1 时为整数），整数和在 float32 /
float64 里都是精确的，所以 224 输入下得分逐位相同。输入不是 224 时 DV_CAP × q 可能不是整数，求和顺序不同可能差最后一位；
check_fit_gpu.py 会报告不一致的比例。
"""
from __future__ import annotations

import numpy as np
import torch

import fit_hyperbola as fh


def _vertical_edge_distance(band):
    """fh.vertical_edge_distance 的向量化版（结果是整数，逐位相同）：每个 band 像素到所在竖直连续段上、下边缘距离的较小值。"""
    H = band.shape[0]
    y = np.arange(H)[:, None]
    last_off = np.maximum.accumulate(np.where(band, -1, y), axis=0)                  # 上方（含自己）最近的非 band 行
    up = np.where(band, y - last_off, 0)
    next_off = np.minimum.accumulate(np.where(band, H, y)[::-1], axis=0)[::-1]     # 下方（含自己）最近的非 band 行
    dn = np.where(band, next_off - y, 0)
    return np.minimum(up, dn).astype(np.float32)


def _prep(band, q):
    """与 fit_seed 开头相同：水平膨胀 GAP 列的 band、封顶的竖直边缘距离。"""
    gap = int(round(fh.GAP * q))
    bg = band.copy()
    for s in range(1, gap + 1):
        bg[:, s:] |= band[:, :-s]; bg[:, :-s] |= band[:, s:]
    dv = np.minimum(_vertical_edge_distance(band), fh.DV_CAP * q)
    return bg, dv


def _grids(box, q):
    """与 fit_seed 相同的顶点 x / y 网格。"""
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 8.0 * q), max(y2 - y1, 8.0 * q)
    step = max(2.0 * q, w / 24.0)
    rx = max(0.5 * w, 16.0 * q)
    xv_grid = (x1 + x2) / 2 + np.arange(-rx, rx + 1e-6, step)
    yv_grid = np.arange(y1 - 8.0 * q, y1 + max(0.5 * h, 16.0 * q) + 1e-6, max(2.0 * q, h / 24.0))
    return xv_grid, yv_grid


def _finish(band, bg, dv, q, xv, yv, sl):
    """选中的一条曲线 (xv, yv, slope)：用 fit_seed 的原代码（P = 1）算 best，再做后半段。返回值与 fit_seed 相同。"""
    H, W = band.shape
    YV, SL = np.array([yv], np.float64), np.array([sl], np.float64)
    A = np.maximum(1.0, np.abs(YV)); B = A / SL
    cols = np.arange(W, dtype=np.float64)
    xa = int(np.clip(round(xv), 0, W - 1))
    yc = YV[:, None] + A[:, None] * (np.sqrt(1.0 + ((cols[None] - xv) / B[:, None]) ** 2) - 1.0)
    yi = np.rint(yc).astype(np.int64)
    inside = (yi >= 0) & (yi < H)
    hit = np.zeros_like(inside)
    val = np.zeros(inside.shape, np.float32)
    pp, xx = np.nonzero(inside)
    hit[pp, xx] = bg[yi[pp, xx], xx]
    val[pp, xx] = dv[yi[pp, xx], xx]
    above = yi < 0
    nr, lr, sr = fh._runs(hit[:, xa:], above[:, xa:], val[:, xa:])
    nl, ll, sl_ = fh._runs(hit[:, xa::-1], above[:, xa::-1], val[:, xa::-1])
    xr = np.where(lr >= 0, xa + lr, xa); xl = np.where(ll >= 0, xa - ll, xa)
    cols_n = nr + nl - ((nr > 0) & (nl > 0))
    score = sr + sl_ - np.where((nr > 0) & (nl > 0), val[:, xa], 0.0)
    best = {"xv": float(xv), "yv": float(YV[0]), "slope": float(SL[0]), "xl": int(xl[0]), "xr": int(xr[0]),
            "support": float(score[0]), "n_cols": int(cols_n[0])}
    # ── 以下与 fit_seed 选完曲线之后的代码相同 ──
    if best["n_cols"] < fh.MIN_SUPPORT * q:
        return None
    yc = yc[0]
    xs = np.arange(best["xl"], best["xr"] + 1)
    on = band[np.clip(np.rint(yc[xs]).astype(int), 0, H - 1), xs] & (np.rint(yc[xs]) >= 0) & (np.rint(yc[xs]) < H)
    if not on.any():
        return None
    best["xl"], best["xr"] = int(xs[np.argmax(on)]), int(xs[len(on) - 1 - np.argmax(on[::-1])])
    xs = np.arange(best["xl"], best["xr"] + 1)
    ys = np.clip(np.rint(yc[xs]).astype(int), 0, H - 1)
    thick = []
    for x, y in zip(xs[:: max(1, len(xs) // 15)], ys[:: max(1, len(xs) // 15)]):
        if not band[y, x]:
            continue
        col = band[:, x]
        up = y
        while up > 0 and col[up - 1]:
            up -= 1
        dn = y
        while dn < H - 1 and col[dn + 1]:
            dn += 1
        thick.append(dn - up + 1)
    th = float(np.median(thick)) if thick else fh.DEFAULT_THICK * q
    th = float(np.clip(th, 4.0 * q, 48.0 * q))
    y_top = float(min(yc[xs].min(), best["yv"] if best["xl"] <= best["xv"] <= best["xr"] else np.inf)) - th / 2
    y_bot = float(yc[xs].max()) + th / 2
    best.update(thick=th, y_top=y_top, y_bot=y_bot)
    return best


def _scan(flat_bg, flat_dv, base, xv, xa, yv, A, B, ncol, sign, H, W):
    """R 条候选曲线（参数都是 [R]）从顶点列向一个方向（sign = ±1）走 ncol 列，同 fit_seed + _runs。
    返回 被支持列数 n [R]、这一段上 dv 的和 s [R]（float64）、顶点列的 dv v0 [R]、走到第 ncol 列时还没断 alive [R]。"""
    dev = xv.device
    k = torch.arange(ncol, device=dev)
    col = xa[:, None] + sign * k                                            # [R, ncol]
    cvalid = (col >= 0) & (col < W)                                         # 超出图像的列当作中断（numpy 版里这些列不存在）
    t = (col.to(torch.float64) - xv[:, None]) / B[:, None]
    yc = yv[:, None] + A[:, None] * (torch.sqrt(1.0 + t * t) - 1.0)         # 与 numpy 相同的运算顺序（float64）
    del t
    yi = torch.round(yc).to(torch.int64)                                    # 五成双，同 np.rint
    del yc
    inside = (yi >= 0) & (yi < H) & cvalid
    lead = (yi < 0) & cvalid
    idx = base[:, None] + yi.clamp(0, H - 1) * W + col.clamp(0, W - 1)
    del yi, col
    hit = flat_bg[idx] & inside
    val = torch.where(inside, flat_dv[idx], torch.zeros((), dtype=flat_dv.dtype, device=dev))
    del idx, inside
    leadc = torch.cumprod(lead.to(torch.int32), -1).bool()
    ok = torch.cumprod((hit | leadc).to(torch.int32), -1).bool()
    run = ok & ~leadc
    return run.sum(-1), (val.to(torch.float64) * run).sum(-1), val[:, 0], ok[:, -1]


def _score_chunk(bg_t, dv_t, img, XV, XA, YV, SL, H, W, window=48):
    """img [D]、XV / XA [D, NX]、YV / SL [D, P]（已按 (顶点 y, slope) 展开）→ 每条候选的得分 [D, NX, P] 和被支持列数。
    两遍：先每条曲线只走 window 列；走到头还没断的那些曲线再走满 W 列重算。断了之后的列对结果没有影响，所以与一遍走满逐位相同。"""
    D, NX = XV.shape
    P = YV.shape[1]
    A = torch.clamp(YV.abs(), min=1.0)
    B = A / SL
    flat_bg, flat_dv = bg_t.reshape(-1), dv_t.reshape(-1)
    shp = (D, NX, P)
    xv = XV[:, :, None].expand(shp).reshape(-1)
    xa = XA[:, :, None].expand(shp).reshape(-1)
    yv = YV[:, None, :].expand(shp).reshape(-1)
    a = A[:, None, :].expand(shp).reshape(-1)
    b = B[:, None, :].expand(shp).reshape(-1)
    base = (img * (H * W))[:, None, None].expand(shp).reshape(-1)
    ncol = min(window, W)
    res = []
    for sign in (1, -1):
        n, s, v0, alive = _scan(flat_bg, flat_dv, base, xv, xa, yv, a, b, ncol, sign, H, W)
        if ncol < W:
            r = alive.nonzero()[:, 0]
            if len(r):
                n2, s2, _, _ = _scan(flat_bg, flat_dv, base[r], xv[r], xa[r], yv[r], a[r], b[r], W, sign, H, W)
                n[r], s[r] = n2, s2
        res.append((n.reshape(shp), s.reshape(shp), v0.reshape(shp)))
    (nr, sr, v0), (nl, sl, _) = res
    both = (nr > 0) & (nl > 0)
    cols_n = nr + nl - both.to(nr.dtype)
    # numpy 版在 float32 里算；dv 为整数时这些和都是精确值，两边相同
    score = sr.to(torch.float32) + sl.to(torch.float32) - torch.where(both, v0, torch.zeros_like(v0))
    return score, cols_n


def fit_images(jobs, device="cuda", budget=2.0e7):
    """jobs: [(dets, band, scale, s_min)]，参数含义同 fh.fit_image。返回每张图的 {检测序号: {...} 或 None}。
    budget = 每批 GPU 上同时展开的取样点数（检测 × 顶点 x × 候选 × 列），控制显存（约 50 字节 / 点）。"""
    dev = torch.device(device)
    slopes = np.asarray(fh.SLOPES, np.float64)
    S = len(slopes)
    outs = [dict() for _ in jobs]
    # 每张图的预处理；按 (H, W) 分组，同组的 band 叠起来
    groups = {}
    for j, (dets, band, scale, s_min) in enumerate(jobs):
        if band.sum() == 0:
            continue
        H, W = band.shape
        q = W / fh.REF_SIZE
        sx, sy = scale
        items = []
        for i, d in enumerate(dets):
            if d[4] < s_min:
                continue
            box = (d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy)
            xg, yg = _grids(box, q)
            items.append((i, xg, yg))
        if not items:
            continue
        bg, dv = _prep(band, q)
        groups.setdefault((H, W), []).append((j, band, bg, dv, q, items))
    for (H, W), imgs in groups.items():
        bg_t = torch.from_numpy(np.stack([g[2] for g in imgs])).to(dev)
        dv_t = torch.from_numpy(np.stack([g[3] for g in imgs]).astype(np.float32)).to(dev)
        flat = [(gi, i, xg, yg) for gi, g in enumerate(imgs) for (i, xg, yg) in g[5]]
        NXm = max(len(f[2]) for f in flat); NYm = max(len(f[3]) for f in flat)
        per = NXm * NYm * S * W
        chunk = max(1, int(budget // per))
        slopes_t = torch.from_numpy(slopes).to(dev)
        for c0 in range(0, len(flat), chunk):
            part = flat[c0:c0 + chunk]
            D = len(part)
            XV = np.zeros((D, NXm)); XA = np.zeros((D, NXm), np.int64); vx = np.zeros((D, NXm), bool)
            YVg = np.zeros((D, NYm)); vy = np.zeros((D, NYm), bool)
            for r, (gi, i, xg, yg) in enumerate(part):
                XV[r, :len(xg)] = xg; vx[r, :len(xg)] = True
                XA[r, :len(xg)] = np.clip(np.round(xg), 0, W - 1).astype(np.int64)   # = int(np.clip(round(xv), 0, W - 1))，五成双
                YVg[r, :len(yg)] = yg; vy[r, :len(yg)] = True
            img = torch.tensor([p[0] for p in part], device=dev)
            YVt = torch.from_numpy(YVg).to(dev)[:, :, None].expand(D, NYm, S).reshape(D, NYm * S)
            SLt = slopes_t[None, None, :].expand(D, NYm, S).reshape(D, NYm * S)
            score, cols_n = _score_chunk(bg_t, dv_t, img, torch.from_numpy(XV).to(dev), torch.from_numpy(XA).to(dev),
                                         YVt.contiguous(), SLt.contiguous(), H, W)
            vp = torch.from_numpy(vy).to(dev)[:, :, None].expand(D, NYm, S).reshape(D, 1, NYm * S)
            score = torch.where(vp, score, torch.full_like(score, -np.inf))
            m = score.max(-1).values                                           # [D, NX]
            P = score.shape[-1]
            ar = torch.arange(P, device=dev)
            kidx = torch.where(score == m[..., None], ar, P).min(-1).values    # 并列取最前面的（同 np.argmax）
            cn = torch.gather(cols_n, -1, kidx[..., None])[..., 0]
            m, kidx, cn = m.cpu().numpy(), kidx.cpu().numpy(), cn.cpu().numpy()
            for r, (gi, i, xg, yg) in enumerate(part):
                j, band, bg, dv, q, _ = imgs[gi]
                best_x, best_s = None, None
                for x in range(len(xg)):                                       # 同 fit_seed 的循环规则
                    if cn[r, x] > 0 and (best_x is None or m[r, x] > best_s):
                        best_x, best_s = x, m[r, x]
                f = None
                if best_x is not None:
                    p = int(kidx[r, best_x])
                    f = _finish(band, bg, dv, q, xg[best_x], yg[p // S], slopes[p % S])
                outs[j][i] = None if f is None else {"box": fh.fit_box(f, H, W), "xv": f["xv"], "yv": f["yv"],
                                                     "slope": f["slope"], "thick": f["thick"], "support": f["support"]}
    return outs


def fit_image(dets, band_bin, scale, s_min, device="cuda"):
    return fit_images([(dets, band_bin, scale, s_min)], device)[0]
