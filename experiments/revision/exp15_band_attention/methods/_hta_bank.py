"""HTA 的模板库（numpy 预计算，CPU，确定性）：以每个 28×28 检测格为框中心的 HBAT 双曲线模板。

格 c = yi*28 + xi 对应像素 (8xi, 8yi)；模板 t = 斜率 s ∈ SLOPES × 半宽 w ∈ WIDTHS（t = i_s*9 + i_w）。
对每个 (c, t) 用不动点迭代求顶点 (xv, yv)，使 HBAT 曲线（中心线 + 厚度 th0，裁到图像内）的框中心落在格上；
算出模板框、17 个曲线上的核心点（u ∈ [-1, 1]）、6 个"越过端点"的点（|u| ∈ {1.15, 1.3, 1.45}），
以及核心点上下 ±delta 像素的侧翼点（y 夹到 [0, 223]，即 replicate 语义：常数图上脊对比恰为 0）。
与 scratchpad/bank_check_d18.py 的 build() / idx() 逐元素相同（离线检查用的就是它）。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SLOPES = np.array([0.8, 1.3, 2.0, 2.8, 3.8, 5.2])
WIDTHS = np.array([8, 12, 17, 24, 34, 48, 68, 96, 128.0])
G, IMG, A_SIZE, A_STRIDE = 28, 224.0, 56, 4
U_CORE = np.linspace(-1, 1, 17)
U_BEYOND = np.array([-1.45, -1.3, -1.15, 1.15, 1.3, 1.45])


def _curve(x, xv, yv, s):
    return yv * np.sqrt(1 + (s * (x - xv) / yv) ** 2)


def _templates(th0):
    xi, yi = np.meshgrid(np.arange(G), np.arange(G))
    xc, yc = (8.0 * xi).reshape(-1, 1, 1), (8.0 * yi).reshape(-1, 1, 1)
    s = SLOPES.reshape(1, -1, 1); w = WIDTHS.reshape(1, 1, -1)
    xc, yc, s, w = [a.astype(float).copy() for a in np.broadcast_arrays(xc, yc, s, w)]
    # 未裁剪时的闭式起点：yv = yc - s²w²/(4 yc)，xv = xc
    xv = xc.copy(); yv = np.maximum(1.0, yc - s * s * w * w / (4 * np.maximum(yc, 1)))
    for _ in range(40):
        ycap = IMG - th0 / 2                       # 中心线到底边（留半个厚度）处的半宽上限
        wcap = np.where(ycap > yv, (yv / s) * np.sqrt(np.maximum((ycap / yv) ** 2 - 1, 0)), 0.0)
        we = np.minimum(w, wcap)
        x1, x2 = np.maximum(0, xv - we), np.minimum(IMG, xv + we)
        y1 = np.maximum(0, yv - th0 / 2); y2 = np.minimum(IMG, _curve(xv + we, xv, yv, s) + th0 / 2)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        xv = xv + 0.7 * (xc - cx); yv = np.maximum(1.0, yv + 0.7 * (yc - cy))
    ok = (np.abs(cx - xc) < 1.5) & (np.abs(cy - yc) < 1.5) & (x2 - x1 >= 8) & (y2 - y1 >= 8) & (we > 0.5 * w)
    box = np.stack([x1, y1, x2, y2], -1)

    def pts(uu):
        X = xv[..., None] + we[..., None] * uu
        return X, _curve(X, xv[..., None], yv[..., None], s[..., None])

    X, Y = pts(U_CORE); Xb, Yb = pts(U_BEYOND)
    T = len(SLOPES) * len(WIDTHS)
    r = lambda a: a.reshape(G * G, T, *a.shape[3:])
    return dict(ok=r(ok), box=r(box), X=r(X), Y=r(Y), Xb=r(Xb), Yb=r(Yb), xv=r(xv), yv=r(yv), we=r(we), s=r(s))


def _idx(X, Y):
    v = (X >= 0) & (X < IMG) & (Y >= 0) & (Y < IMG)
    j = np.clip((X // A_STRIDE).astype(int), 0, A_SIZE - 1); i = np.clip((Y // A_STRIDE).astype(int), 0, A_SIZE - 1)
    return i * A_SIZE + j, v


@lru_cache(maxsize=4)
def build_bank(delta=18.0, th0=14.0, min_core=5):
    """返回 dict（numpy）：
    i_on / i_up / i_dn (784, 54, 17)  56×56 展平索引（核心点 / 上侧翼 / 下侧翼）
    v_on (784, 54, 17) float          核心点在图内
    i_b, v_b (784, 54, 6)             越端点
    valid (784, 54) bool              模板有效（不动点收敛到格上、框够大、未被底边截掉一半以上、≥ min_core 个核心点在图内）
    box (784, 54, 4)                  模板框（输入坐标 224）
    """
    bk = _templates(float(th0))
    i_on, v_on = _idx(bk["X"], bk["Y"])
    i_up, _ = _idx(bk["X"], np.clip(bk["Y"] - delta, 0, IMG - 1))
    i_dn, _ = _idx(bk["X"], np.clip(bk["Y"] + delta, 0, IMG - 1))
    i_b, v_b = _idx(bk["Xb"], bk["Yb"])
    valid = bk["ok"] & (v_on.sum(-1) >= min_core)
    return dict(i_on=i_on, i_up=i_up, i_dn=i_dn, v_on=v_on.astype(np.float32), i_b=i_b, v_b=v_b.astype(np.float32),
                valid=valid, box=bk["box"], templates=bk)
