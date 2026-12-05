"""实验 14：拟合定框（exp1_basic/fit_hyperbola.py 的 fit_seed）搬到 GPU，并做成可以求导的一层。

    fit_image_gpu(dets, band_bin, scale, s_min)      硬版本（推理），输出与 fit_hyperbola.fit_image 相同（check.py hard 逐个比对）
    fit_loss(a_logit, wh_p, off_p, ...)              训练用：一个 batch 的全部目标一起拟合；前向 = 硬版本的拟合框，反向 = 软版本的梯度

候选曲线的网格、打分、取最大的规则照抄 fit_seed：GPU 只做"给全部候选曲线打分"（一个种子约 5000 条 × 224 列，一个 batch 的种子一起算），
选中那一条的收尾（两端按原始 band 收回、量厚度、上下范围）直接用 fit_seed 的 numpy 代码（_finish）。

可求导的做法（README"逐步对应"表；与设计稿不同的地方见 README"实现时的改动"）：
    band        前向 A > t，反向用 sigmoid((A − t) / SHARP) 的梯度（straight-through）
    缺口容忍    G = 水平 7 列窗口里 A 最大的那个像素的 P（前向 = band 水平膨胀 3 列）
    到上下边缘  up(y) = P(y)·(1 + up(y − 1)) 做 12 步，上下取较小值 → D（前向 = min(竖直距离, 12)）
    断了就停    从顶点向外对 G 累乘 = 存活概率；曲线还在图像上方的前导列不算支持也不算中断
    得分        Σ 存活概率 × D
    左右范围    on = 存活概率 × P；x1 = Σ_c Π_{c' ≤ c}(1 − on_c')，x2 = W − Σ_c Π_{c' ≥ c}(1 − on_c')（前向 = 硬版本收回两端之后的范围）
    上下范围    最高点 = 曲线在 [x1, x2 − 1] 里离顶点最近处的 y，最低点 = 两端点 y 的较大值，各加减半个厚度（厚度不传梯度）
    选曲线      前向取硬规则选中的那条，反向用得分最高的 TOPK 条上 softmax(得分 / TAU) 加权平均的梯度
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REV = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REV / "exp1_basic"))
import fit_hyperbola as fh  # noqa: E402

SHARP = 0.1     # 软阈值的宽度（设计稿）
TAU = 12.0      # softmax 的温度 = DV_CAP：得分差一整列的满分支持，权重差 e 倍。开跑前定死，不调
TOPK = 128      # 反向只在得分最高的 TOPK 条候选曲线上做 softmax（被截掉的权重比例记在 stats 的 top_mass 里）
CHUNK = 12e6    # 打分时一次处理的 (种子 × 候选 × 列) 元素数上限（显存）
F64 = torch.float64


# ───────────────────────── band → 三张图 ─────────────────────────
class Maps:
    """P（band）、G（水平膨胀）、D（到上下边缘的竖直距离，封顶）：[B, H, W] float32。band_np：[B, H, W] numpy bool，给收尾用。"""

    def __init__(self, P, G, D, band_np):
        self.P, self.G, self.D, self.band_np = P, G, D, band_np
        self.B, self.H, self.W = P.shape
        self.M = torch.stack([P.reshape(-1), G.reshape(-1), D.reshape(-1)])     # [3, B·H·W]
        self.bg = G.detach().reshape(-1) > 0.5
        self.dv = D.detach().reshape(-1)


def _edge_distance(P, cap):
    """up(y) = P(y)·(1 + up(y − 1))，做 cap 步；二值输入时 = min(向上连续的 band 像素数, cap)。向下同理，取较小值。P：[B, H, W]。"""
    up = torch.zeros_like(P); dn = torch.zeros_like(P)
    z = torch.zeros_like(P[:, :1])
    for _ in range(cap):
        up = P * (1.0 + torch.cat([z, up[:, :-1]], 1))
        dn = P * (1.0 + torch.cat([dn[:, 1:], z], 1))
    return torch.minimum(up, dn)


def make_maps(P, A=None):
    """P：[B, H, W] 或 [H, W] float32（二值，或带 straight-through 梯度的二值）。A：决定"窗口里取哪个像素"的图（不给 = P 本身）。"""
    if P.dim() == 2:
        P = P[None]; A = None if A is None else A[None]
    B, H, W = P.shape
    q = W / fh.REF_SIZE
    gap, cap = int(round(fh.GAP * q)), fh.DV_CAP * q
    assert abs(cap - round(cap)) < 1e-9, "封顶值必须是整数（输入宽度是 56 的倍数）"
    src = (P if A is None else A).detach()
    _, idx = F.max_pool2d(src[:, None], (1, 2 * gap + 1), stride=1, padding=(0, gap), return_indices=True)
    off = (torch.arange(B, device=P.device) * H * W)[:, None]
    G = P.reshape(-1)[(idx.reshape(B, -1) + off).reshape(-1)].reshape(B, H, W)
    D = _edge_distance(P, int(round(cap)))
    return Maps(P, G, D, (P.detach() > 0.5).cpu().numpy())


def maps_from_band(band_bin, device):
    """硬版本：band_bin 是 numpy bool，[H, W] 或 [B, H, W]（输入分辨率）。"""
    b = np.ascontiguousarray(band_bin)
    m = make_maps(torch.from_numpy(b).to(device=device, dtype=torch.float32))
    m.band_np = b if b.ndim == 3 else b[None]
    return m


_UP = {}


def upsample(A, size):
    """双线性放大（align_corners=False，与 cv2.resize INTER_LINEAR / F.interpolate 同一组权重），写成两次矩阵乘：
    确定性模式下 F.interpolate 的反向传播不可用。A：[..., h, w]。"""
    def mat(n_in, n_out):
        key = (n_in, n_out, A.device)
        if key not in _UP:
            s = ((torch.arange(n_out, dtype=F64) + 0.5) * (n_in / n_out) - 0.5).clamp(min=0)
            i0 = s.floor().long().clamp(max=n_in - 1); i1 = (i0 + 1).clamp(max=n_in - 1)
            lam = s - i0
            M = torch.zeros(n_out, n_in, dtype=F64)
            r = torch.arange(n_out)
            M[r, i0] += 1 - lam; M[r, i1] += lam
            _UP[key] = M.float().to(A.device)
        return _UP[key]
    return mat(A.shape[-2], size[0]) @ A @ mat(A.shape[-1], size[1]).T


def soft_band(A_up, t):
    """前向 A_up > t，反向 sigmoid((A_up − t) / SHARP) 的梯度。"""
    ps = torch.sigmoid((A_up - t) / SHARP)
    return ps + ((A_up > t).to(ps.dtype) - ps).detach()


# ───────────────────────── 候选曲线（照抄 fit_seed） ─────────────────────────
def candidate_grid(box, W, slopes=None):
    q = W / fh.REF_SIZE
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = max(x2 - x1, 8.0 * q), max(y2 - y1, 8.0 * q)
    step = max(2.0 * q, w / 24.0)
    rx = max(0.5 * w, 16.0 * q)
    xv = (x1 + x2) / 2 + np.arange(-rx, rx + 1e-6, step)
    yv = np.arange(y1 - 8.0 * q, y1 + max(0.5 * h, 16.0 * q) + 1e-6, max(2.0 * q, h / 24.0))
    YV, SL = np.meshgrid(yv, fh.SLOPES if slopes is None else slopes, indexing="ij")
    return xv, YV.ravel(), SL.ravel()


class Grids:
    """T 个种子的候选曲线，补齐成同样大小：xv / xa / vx [T, X]，YV / SL / vp [T, P]（v* = 是否真实存在）。numpy 原件留在 .np 里。"""

    def __init__(self, boxes, W, device, slopes=None):
        gs = [candidate_grid(b, W, slopes) for b in boxes]
        T = len(gs)
        X = max(len(g[0]) for g in gs); P = max(len(g[1]) for g in gs)
        xv = np.zeros((T, X)); vx = np.zeros((T, X), bool); YV = np.zeros((T, P)); SL = np.ones((T, P)); vp = np.zeros((T, P), bool)
        for i, (a, b, c) in enumerate(gs):
            xv[i] = a[-1]; xv[i, :len(a)] = a; vx[i, :len(a)] = True
            YV[i] = b[0]; SL[i] = c[0]; YV[i, :len(b)] = b; SL[i, :len(c)] = c; vp[i, :len(b)] = True
        self.np = (xv, YV, SL)
        self.T, self.X, self.P = T, X, P
        xa = np.clip(np.rint(xv), 0, W - 1).astype(np.int64)
        tt = lambda a, dt: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
        self.xv, self.YV, self.SL = tt(xv, F64), tt(YV, F64), tt(SL, F64)
        self.xa, self.vx, self.vp = tt(xa, torch.long), tt(vx, torch.bool), tt(vp, torch.bool)
        self.xa_np = xa


def _outward(mask, right, left):
    """mask：[..., W] bool。从顶点列向左右两边做"一路都为真"。"""
    r = torch.where(right, mask, True).to(torch.uint8).cummin(-1).values
    l = torch.where(left, mask, True).to(torch.uint8).flip(-1).cummin(-1).values.flip(-1)
    return torch.where(right, r, l).bool()


def _curves(xv, YV, SL, xa, img, H, W):
    """曲线在每一列的 y（float64，与 fit_seed 同一算式）→ 取最近像素在 [B·H·W] 里的下标、是否在图内、是否还在图像上方的前导列。
    xv / YV / SL / xa / img 可以互相广播（最后一维留给列）。"""
    cols = torch.arange(W, dtype=F64, device=xv.device)
    A = YV.abs().clamp(min=1.0); B = A / SL
    yc = YV + A * (torch.sqrt(1.0 + ((cols - xv) / B) ** 2) - 1.0)
    yi = torch.round(yc).long()
    inside = (yi >= 0) & (yi < H)
    ci = torch.arange(W, device=xv.device)
    flat = img * (H * W) + yi.clamp(0, H - 1) * W + ci
    right, left = ci >= xa, ci <= xa
    lead = _outward(yi < 0, right, left)
    return flat, inside, lead, right, left


@torch.no_grad()
def _score_chunk(maps, img, xv, YV, SL, xa, vx, vp):
    """[t, X, P]：得分（不存在的候选 = −inf）、支持列数、左右最后一个被支持的列（相对顶点列）。"""
    H, W = maps.H, maps.W
    flat, inside, lead, right, left = _curves(xv[:, :, None, None], YV[:, None, :, None], SL[:, None, :, None],
                                              xa[:, :, None, None], img[:, None, None, None], H, W)
    hit = maps.bg[flat] & inside
    val = maps.dv[flat] * inside
    del flat, inside
    ok = _outward(hit | lead, right, left)
    run = ok & ~lead
    runR, runL = run & right, run & left
    nr, nl = runR.sum(-1), runL.sum(-1)
    both = (nr > 0) & (nl > 0)
    cols_n = nr + nl - both.long()
    va = val.gather(-1, xa[:, :, None, None].expand(*val.shape[:3], 1)).squeeze(-1)
    score = (val * runR).sum(-1) + (val * runL).sum(-1) - va * both
    lastR = torch.where(nr > 0, (ok & right).sum(-1) - 1, torch.full_like(nr, -1))
    lastL = torch.where(nl > 0, (ok & left).sum(-1) - 1, torch.full_like(nl, -1))
    valid = vx[:, :, None] & vp[:, None, :]
    score = torch.where(valid, score, torch.full_like(score, float("-inf")))
    cols_n = torch.where(valid, cols_n, torch.zeros_like(cols_n))
    return score, cols_n, lastR, lastL


@torch.no_grad()
def score_batch(maps, img, g):
    """给 T 个种子的全部候选曲线打分并按硬规则选最佳（规则同 fit_seed：每个顶点 x 先取得分最高的一条（第一个最大值），
    被支持的列数为 0 的不要，再在各顶点 x 之间取得分最高的第一个）。img：[T] 每个种子在哪张图。
    返回 score [T, X·P]、best（numpy：found, x 下标, p 下标, xl, xr, 得分, 列数）。"""
    per = g.X * g.P * maps.W
    step = max(1, int(CHUNK // per))
    parts = [_score_chunk(maps, img[s:s + step], g.xv[s:s + step], g.YV[s:s + step], g.SL[s:s + step], g.xa[s:s + step],
                          g.vx[s:s + step], g.vp[s:s + step]) for s in range(0, g.T, step)]
    score, cols_n, lastR, lastL = (torch.cat(z) for z in zip(*parts))
    T = g.T
    ar = torch.arange(T, device=score.device)
    sc, k = score.max(dim=2)                                                  # [T, X]
    elig = (cols_n.gather(2, k[..., None]).squeeze(-1) > 0) & g.vx
    xs = torch.where(elig, sc, torch.full_like(sc, -1.0)).argmax(1)
    ks = k[ar, xs]
    a0 = g.xa[ar, xs]
    lr, ll = lastR[ar, xs, ks], lastL[ar, xs, ks]
    xl = torch.where(ll >= 0, a0 - ll, a0); xr = torch.where(lr >= 0, a0 + lr, a0)
    ints = torch.stack([elig.any(1).long(), xs, ks, xl, xr, cols_n[ar, xs, ks]], 1).cpu().numpy()
    sup = score[ar, xs, ks].double().cpu().numpy()
    best = []
    xv_np, YV_np, SL_np = g.np
    for i in range(T):
        f, x, p, l, r, n = (int(v) for v in ints[i])
        best.append(None if not f else {"xv": float(xv_np[i, x]), "yv": float(YV_np[i, p]), "slope": float(SL_np[i, p]),
                                        "xl": l, "xr": r, "support": float(sup[i]), "n_cols": n, "flat_index": x * g.P + p})
    return score.reshape(T, -1), best


def _finish(best, band):
    """fit_seed 选出最佳曲线之后的部分，原样照抄：两端按原始 band 收回、量厚度、上下范围。band：numpy bool [H, W]。"""
    H, W = band.shape
    q = W / fh.REF_SIZE
    if best is None or best["n_cols"] < fh.MIN_SUPPORT * q:
        return None
    best = {k: v for k, v in best.items() if k != "flat_index"}
    a = max(1.0, abs(best["yv"])); b = a / best["slope"]
    yc = best["yv"] + a * (np.sqrt(1.0 + ((np.arange(W, dtype=np.float64) - best["xv"]) / b) ** 2) - 1.0)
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


# ───────────────────────── 硬版本（推理） ─────────────────────────
@torch.no_grad()
def fit_seeds_gpu(maps, img, boxes, slopes=None):
    """一批种子（img[i] = 第 i 个种子在 maps 的哪张图）→ 与 fit_hyperbola.fit_seed 相同的返回值列表。"""
    if not len(boxes):
        return []
    g = Grids(boxes, maps.W, maps.P.device, slopes)
    _, best = score_batch(maps, torch.as_tensor(img, device=maps.P.device), g)
    return [_finish(b, maps.band_np[i]) for b, i in zip(best, img)]


def fit_image_gpu(dets, band_bin, scale, s_min, device, slopes=None):
    """与 fit_hyperbola.fit_image 相同：{检测序号: dict(box, xv, yv, slope, thick, support) 或 None}。"""
    H, W = band_bin.shape
    sx, sy = scale
    if band_bin.sum() == 0:
        return {}
    idx = [i for i, d in enumerate(dets) if d[4] >= s_min]
    fits = fit_seeds_gpu(maps_from_band(band_bin, device), [0] * len(idx),
                         [(dets[i][0] * sx, dets[i][1] * sy, dets[i][2] * sx, dets[i][3] * sy) for i in idx], slopes)
    return {i: None if f is None else {"box": fh.fit_box(f, H, W), "xv": f["xv"], "yv": f["yv"], "slope": f["slope"],
                                       "thick": f["thick"], "support": f["support"]} for i, f in zip(idx, fits)}


# ───────────────────────── 软版本（训练） ─────────────────────────
def soft_curves(maps, xv, YV, SL, xa, img, thick):
    """软量。xv / YV / SL：[T, K, 1] float64，xa / img：[T, K, 1] / [T, 1, 1] long，thick：[T, 1]。
    返回 dict(score, n, x1, x2 [T, K], box [T, K, 4])，对 maps.M 可求导。二值输入时 score / x1 / x2 与硬版本相同
    （n 只在"顶点在图像上方且两翼都有支持"时比硬版本多 1）。"""
    H, W = maps.H, maps.W
    flat, inside, lead, right, left = _curves(xv, YV, SL, xa, img, H, W)
    S = maps.M[:, flat] * inside                                    # [3, T, K, W]
    p, g, d = S[0], S[1], S[2]
    h = torch.where(lead, torch.ones_like(g), g)
    one = torch.ones_like(h)
    alive = torch.where(right, torch.where(right, h, one).cumprod(-1), torch.where(left, h, one).flip(-1).cumprod(-1).flip(-1))
    run = alive * (~lead)
    score = (run * d).sum(-1)
    on = run * p
    x1 = (1.0 - on).cumprod(-1).sum(-1)
    x2 = W - (1.0 - on).flip(-1).cumprod(-1).sum(-1)
    xvf, YVf = xv[..., 0].float(), YV[..., 0].float()
    Af = YVf.abs().clamp(min=1.0); Bf = Af / SL[..., 0].float()

    def y_at(x):
        return YVf + Af * (torch.sqrt(1.0 + ((x - xvf) / Bf) ** 2) - 1.0)

    xl, xr = x1, x2 - 1.0
    y_top = y_at(torch.minimum(torch.maximum(xvf, xl), xr)) - thick / 2
    y_bot = torch.maximum(y_at(xl), y_at(xr)) + thick / 2
    box = torch.stack([x1.clamp(0, W), y_top.clamp(0, H), x2.clamp(0, W), y_bot.clamp(0, H)], -1)
    return {"score": score, "n": run.sum(-1), "x1": x1, "x2": x2, "box": box}


def fit_soft(maps, img, boxes, slopes=None, topk=TOPK, tau=TAU, full_soft=False):
    """训练用。img：[T] 每个种子在哪张图，boxes：T 个种子框（输入分辨率）。
    返回 dict：valid [T] bool（硬版本有拟合框、且拟合框不太小 → 这个目标算拟合损失）、box [T, 4]（前向 = 硬版本的拟合框，
    反向 = softmax 加权平均的梯度）、hard（硬版本结果列表）、hard_box [T, 4]、box0（选中曲线的软框，检查用）、top_mass [T]。
    full_soft=True：前向也用 softmax 加权平均。"""
    H, W, dev = maps.H, maps.W, maps.P.device
    T = len(boxes)
    g = Grids(boxes, W, dev, slopes)
    img_t = torch.as_tensor(img, device=dev)
    score, best = score_batch(maps, img_t, g)
    hard = [_finish(b, maps.band_np[i]) for b, i in zip(best, img)]
    hard_box = [fh.fit_box(h, H, W) if h is not None else (0.0, 0.0, 0.0, 0.0) for h in hard]
    valid = np.array([h is not None and hb[2] - hb[0] >= 2 and hb[3] - hb[1] >= 2 for h, hb in zip(hard, hard_box)])  # 同 apply_fits
    star = torch.as_tensor([b["flat_index"] if b is not None else 0 for b in best], device=dev)
    ar = torch.arange(T, device=dev)
    K = min(topk, score.shape[1])
    s2 = score.clone(); s2[ar, star] = float("inf")
    top = s2.topk(K, dim=1).indices                                              # [T, K]，第 0 个 = 硬规则选中的那条
    keep = score.gather(1, top) > 0
    keep[:, 0] = True
    with torch.no_grad():
        pos = score > 0
        e = torch.where(pos, torch.exp((score.double() - score[ar, star].double()[:, None]) / tau), torch.zeros_like(score, dtype=F64))
        mass = (e.gather(1, top) * keep).sum(1) / e.sum(1).clamp(min=1e-300)
    xi, ki = top // g.P, top % g.P
    th = torch.as_tensor([h["thick"] if h is not None else fh.DEFAULT_THICK for h in hard], device=dev, dtype=torch.float32)[:, None]
    s = soft_curves(maps, g.xv.gather(1, xi)[..., None], g.YV.gather(1, ki)[..., None], g.SL.gather(1, ki)[..., None],
                    g.xa.gather(1, xi)[..., None], img_t[:, None, None], th)
    w = torch.softmax(torch.where(keep, s["score"] / tau, torch.full_like(s["score"], float("-inf"))), 1)
    avg = (w[..., None] * s["box"]).sum(1)
    out = avg if full_soft else s["box"][:, 0].detach() + avg - avg.detach()
    return {"valid": valid, "box": out, "hard": hard, "hard_box": torch.tensor(hard_box), "box0": s["box"][:, 0].detach(),
            "soft0": {k: s[k][:, 0].detach() for k in ("score", "n", "x1", "x2")}, "top_mass": mass}


@torch.no_grad()
def fit_seeds_full_soft(A_up, t, img, boxes, slopes=None, tau=TAU, chunk=4):
    """全软推理（参考组，README"推理"一节）：band 不二值化（P = sigmoid((A − t) / SHARP)），每个种子的全部候选曲线
    按 softmax(软得分 / τ) 加权平均出拟合框。厚度沿用硬的量法（A > t 上硬版本选中曲线的厚度，没有就用默认值）。
    期望支持列数 Σ w·n 少于 MIN_SUPPORT，或拟合框宽 / 高 < 2 px → None（保留原框）。A_up：[B, H, W]（输入分辨率）。
    返回与 fit_seeds_gpu 同样长的列表，元素是 dict(box, support) 或 None。"""
    dev = A_up.device
    soft = make_maps(torch.sigmoid((A_up - t) / SHARP), A_up)
    hard_maps = make_maps((A_up > t).float())
    H, W = soft.H, soft.W
    q = W / fh.REF_SIZE
    hard = fit_seeds_gpu(hard_maps, img, boxes, slopes)
    out = []
    for s0 in range(0, len(boxes), chunk):
        g = Grids(boxes[s0:s0 + chunk], W, dev, slopes)
        im = torch.as_tensor(img[s0:s0 + chunk], device=dev)
        K = g.X * g.P
        kk = torch.arange(K, device=dev)[None].expand(g.T, K)
        xi, ki = kk // g.P, kk % g.P
        th = torch.as_tensor([h["thick"] if h is not None else fh.DEFAULT_THICK * q for h in hard[s0:s0 + chunk]],
                             device=dev, dtype=torch.float32)[:, None]
        s = soft_curves(soft, g.xv.gather(1, xi)[..., None], g.YV.gather(1, ki)[..., None], g.SL.gather(1, ki)[..., None],
                        g.xa.gather(1, xi)[..., None], im[:, None, None], th)
        valid = g.vx.gather(1, xi) & g.vp.gather(1, ki) & (s["score"] > 0)
        z = torch.where(valid, s["score"] / tau, torch.full_like(s["score"], float("-inf")))
        any_v = valid.any(1)
        w = torch.softmax(torch.where(any_v[:, None], z, torch.zeros_like(z)), 1) * valid
        box = (w[..., None] * s["box"]).sum(1).cpu().numpy()
        n = (w * s["n"]).sum(1).cpu().numpy()
        sup = (w * s["score"]).sum(1).cpu().numpy()
        for j in range(g.T):
            b = [float(v) for v in box[j]]
            ok = bool(any_v[j]) and n[j] >= fh.MIN_SUPPORT * q and b[2] - b[0] >= 2 and b[3] - b[1] >= 2
            out.append({"box": b, "support": float(sup[j]), "n_cols": float(n[j])} if ok else None)
    return out


def giou_loss(a, b):
    """1 − GIoU，a / b：[..., 4]（x1, y1, x2, y2）。"""
    ix = (torch.minimum(a[..., 2], b[..., 2]) - torch.maximum(a[..., 0], b[..., 0])).clamp(min=0)
    iy = (torch.minimum(a[..., 3], b[..., 3]) - torch.maximum(a[..., 1], b[..., 1])).clamp(min=0)
    inter = ix * iy
    union = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]) + (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1]) - inter
    hull = (torch.maximum(a[..., 2], b[..., 2]) - torch.minimum(a[..., 0], b[..., 0])) * \
           (torch.maximum(a[..., 3], b[..., 3]) - torch.minimum(a[..., 1], b[..., 1]))
    return 1.0 - (inter / union.clamp(min=1e-6) - (hull - union) / hull.clamp(min=1e-6))


def fit_loss(a_logit, wh_p, off_p, wh_t, off_t, pos, t, off_clip, merge="union", stride=8, per_target=False):
    """一个 batch 的拟合损失（float32，不走混合精度）。
    每个真值目标（正样本格）：种子框 = 该格上 wh / offset 头解码出的框（搜索范围用它的数值）；合并框 = 种子框（带梯度，回到 wh / offset 头）
    与拟合框（带梯度，回到 band）按 merge 合并；损失 = 1 − GIoU(合并框, 真值框)，按目标平均。没有拟合框的目标不算。返回 (loss, stats)。"""
    a_logit, wh_p, off_p = a_logit.float(), wh_p.float(), off_p.float()
    IMG_H, IMG_W = a_logit.shape[-2] * 4, a_logit.shape[-1] * 4
    cells = (pos[:, 0] > 0).nonzero()
    zero = a_logit.sum() * 0.0
    if not len(cells):
        return zero, {"n_fit": 0, "n_skip": 0, "mass": None, "giou_seed": None, "giou_merged": None}
    b, yi, xi = cells[:, 0], cells[:, 1], cells[:, 2]

    def decode(wh, off, clip):
        bw, bh = wh[b, 0, yi, xi] * IMG_W, wh[b, 1, yi, xi] * IMG_H
        ox, oy = off[b, 0, yi, xi], off[b, 1, yi, xi]
        if clip is not None:
            ox, oy = ox.clamp(-clip, clip), oy.clamp(-clip, clip)
        cx, cy = (xi + ox) * stride, (yi + oy) * stride
        return torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], -1)

    seed, gt = decode(wh_p, off_p, off_clip), decode(wh_t.float(), off_t.float(), None)
    A_up = upsample(torch.sigmoid(a_logit[:, 0]), (IMG_H, IMG_W))
    maps = make_maps(soft_band(A_up, t), A_up)
    r = fit_soft(maps, b.tolist(), seed.detach().cpu().tolist())
    v = torch.as_tensor(r["valid"], device=seed.device)
    if not v.any():
        return zero, {"n_fit": 0, "n_skip": len(cells), "mass": None, "giou_seed": None, "giou_merged": None}
    fb, sd, gg = r["box"][v], seed[v], gt[v]
    if merge == "union":
        m = torch.stack([torch.minimum(sd[:, 0], fb[:, 0]), torch.minimum(sd[:, 1], fb[:, 1]),
                         torch.maximum(sd[:, 2], fb[:, 2]), torch.maximum(sd[:, 3], fb[:, 3])], -1)
    elif merge == "blend":
        m = (sd + fb) / 2
    else:
        m = fb
    lv = giou_loss(m, gg)
    with torch.no_grad():
        st = torch.stack([lv.mean(), giou_loss(sd, gg).mean(), r["top_mass"][v].double().mean().float()]).tolist()
    stats = {"n_fit": int(v.sum()), "n_skip": int((~v).sum()), "mass": st[2], "giou_merged": 1.0 - st[0], "giou_seed": 1.0 - st[1]}
    if per_target:      # 诊断用（diag_split.py），训练不走这里
        def iou(a, c):
            ix = (torch.minimum(a[:, 2], c[:, 2]) - torch.maximum(a[:, 0], c[:, 0])).clamp(min=0)
            iy = (torch.minimum(a[:, 3], c[:, 3]) - torch.maximum(a[:, 1], c[:, 1])).clamp(min=0)
            u = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]) + (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]) - ix * iy
            return (ix * iy / u.clamp(min=1e-6)).tolist()
        with torch.no_grad():
            stats.update(giou_merged_all=(1.0 - lv).tolist(), giou_seed_all=(1.0 - giou_loss(sd, gg)).tolist(),
                         giou_fit_all=(1.0 - giou_loss(fb, gg)).tolist(), iou_seed_all=iou(sd, gg), iou_merged_all=iou(m, gg))
    return lv.mean(), stats
