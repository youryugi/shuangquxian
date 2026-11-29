"""Round 2 前的可分性探针（不训练网络）：stage 1 候选的框保持不变，只问"沿曲线的图像证据能不能帮排序"。

对 curve_local 的每个候选（框 + 曲线参数），在原图上算手工特征：
  E = |I − 行中位数|（去水平层位），3×3 平滑，再除以本图 E 的中位数
  box   : 框内 E 均值、框内 − 外圈 8 px 的 E 均值（区域对照）
  curve : 沿候选曲线、法向 ±厚度/2 的 E 均值（按弧长加权）curve_on；减去法向两侧偏开 5–8 px 的 E 均值 curve_contrast；
          沿弧 E > 1.5 的弧长比例 curve_cov；curve_on 减去同顶点同范围、slope ×0.6 / ×1.6 时 curve_on 的较大者 curve_shape
  coh   : 相干叠加（带符号 R，按双曲线时差逐道对齐后叠加）：叠加能量 curve_stack、semblance curve_semb、
          semblance 减去错 slope 时的较大者 semb_shape。上面的 curve_* 都先取绝对值，是非相干累积
然后：
  1. AUC：分数低于阈值的 TP vs 阈值以上的背景 FP（与所有 GT 的 IoU < 0.1）
  2. 重新打分：每个 seed 在合并验证集上拟合 logistic 回归 [logit(stage 1 分数), 特征]，测试集上算
     AP50、固定 precision 下的 recall、F1@验证集阈值。框不变，所以差别只来自排序。

    python probe_separability.py [--exp curve_local] [--datasets shared/datasets]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "shared")); sys.path.insert(0, str(REV / "exp1_basic")); sys.path.insert(0, str(HERE))
from evaluate import ap50, box_iou, clip_box, collect, prf_at, select_conf  # noqa: E402
import train_curve as tc  # noqa: E402

IMG = 224
FEATS = {"box": ["box_mean", "box_contrast"], "curve": ["curve_on", "curve_contrast", "curve_cov", "curve_shape"],
         "coh": ["curve_stack", "curve_semb", "semb_shape"]}
SETS = {"F0 分数": [], "F_box 区域": FEATS["box"], "F_curve 沿曲线(on, 法向对比)": ["curve_on", "curve_contrast"],
        "F_shape 沿曲线(on, 错 slope 对比)": ["curve_on", "curve_shape"], "F_curve_all": FEATS["curve"],
        "F_all": FEATS["box"] + FEATS["curve"],
        "F_coh 相干(stack, semblance)": ["curve_stack", "curve_semb"], "F_box+coh": FEATS["box"] + ["curve_stack", "curve_semb"]}
PROF = np.arange(-12, 13)   # 相干叠加时每一道取的时间窗（px，竖直方向）
COV_THR = 1.5     # 沿弧"有信号"：E > 本图中位数的 1.5 倍
P_TARGET = 0.57   # curve_local 在验证集阈值下的 test precision


_ecache, _rcache = {}, {}


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), np.float32) / 255.0


def signed(path):
    """去水平层位后的带符号 B-scan，除以全图标准差。"""
    if path not in _rcache:
        im = load_gray(path)
        r = im - np.median(im, axis=1, keepdims=True)
        _rcache[path] = r / max(float(r.std()), 1e-6)
    return _rcache[path]


def energy(path):
    if path not in _ecache:
        im = load_gray(path)
        e = np.abs(im - np.median(im, axis=1, keepdims=True))
        e = uniform_filter(e, 3)
        _ecache[path] = e / max(float(np.median(e)), 1e-6)
    return _ecache[path]


def samp(E, xs, ys):
    ok = (xs >= 0) & (xs <= IMG - 1) & (ys >= 0) & (ys <= IMG - 1)
    v = map_coordinates(E, [np.clip(ys, 0, IMG - 1), np.clip(xs, 0, IMG - 1)], order=1, mode="nearest")
    return v, ok


def box_feats(E, b):
    x1, y1, x2, y2 = [int(round(v)) for v in clip_box(b[:4], IMG, IMG)[:4]]
    x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
    inner = E[y1:y2, x1:x2]
    X1, Y1, X2, Y2 = max(0, x1 - 8), max(0, y1 - 8), min(IMG, x2 + 8), min(IMG, y2 + 8)
    outer = E[Y1:Y2, X1:X2]
    ring_n = outer.size - inner.size
    ring = (outer.sum() - inner.sum()) / ring_n if ring_n > 0 else inner.mean()
    return float(inner.mean()), float(inner.mean() - ring)


def curve_feats(E, c):
    xv, yv, s, w, th = c[:5]
    dx = np.arange(-w, w + 0.5, 1.0)
    x = xv + dx
    y = np.array([tc.curve_y(d, yv, s) for d in dx])
    dy = np.array([tc.curve_y(d + 0.5, yv, s) - tc.curve_y(d - 0.5, yv, s) for d in dx])
    nrm = np.sqrt(1 + dy ** 2)
    nx, ny = -dy / nrm, 1.0 / nrm                     # 单位法向
    wgt = nrm                                         # 弧长权重
    h = max(2.0, th / 2.0)
    on_offs = np.arange(-h, h + 0.01, 1.0)
    off_offs = np.concatenate([-(h + np.arange(5, 9)), h + np.arange(5, 9)])

    def band(offs):
        vals, oks = [], []
        for o in offs:
            v, ok = samp(E, x + o * nx, y + o * ny)
            vals.append(v); oks.append(ok)
        V, K = np.stack(vals), np.stack(oks)
        return (V * K).sum(0), K.sum(0)

    von, kon = band(on_offs)
    voff, koff = band(off_offs)
    use = (kon > 0) & (koff > 0)
    if use.sum() < 3:
        return 0.0, 0.0, 0.0
    on = von[use] / kon[use]; off = voff[use] / koff[use]; ww = wgt[use]
    m_on = float((on * ww).sum() / ww.sum())
    return m_on, m_on - float((off * ww).sum() / ww.sum()), float((ww * (on > COV_THR)).sum() / ww.sum())


def coherence_feats(R, c):
    """相干叠加（NMO 式）：每一道（列 x = x_v + dx）按假设的双曲线把时间窗 y_c(dx) + PROF 对齐，
    在带符号的 R 上逐道叠加。stack = 叠加后波形的能量（噪声按 1/N 下降）；semblance = 叠加能量 / (N × 各道能量和)。"""
    xv, yv, s, w = c[:4]
    dx = np.arange(-round(w), round(w) + 1, 1.0)
    x = xv + dx
    yc = np.array([tc.curve_y(d, yv, s) for d in dx])
    ok = (x >= 0) & (x <= IMG - 1) & (yc + PROF[0] >= 0) & (yc + PROF[-1] <= IMG - 1)
    if ok.sum() < 5:
        return 0.0, 0.0
    xs = np.repeat(x[ok][:, None], len(PROF), 1); ys = yc[ok][:, None] + PROF[None, :]
    P = map_coordinates(R, [ys.ravel(), xs.ravel()], order=1, mode="nearest").reshape(xs.shape)   # (N 道, 时间窗)
    n = P.shape[0]
    st = P.sum(0)
    return float(np.mean((st / n) ** 2)), float((st ** 2).sum() / (n * (P ** 2).sum() + 1e-9))


def candidates(rd, ds, phase, gt_phase):
    """返回每个候选的 dict：stem、box、score、特征、stage 1 排序下是否 TP、与所有 GT 的最大 IoU。"""
    boxes = json.load(open(rd / f"preds_{phase}.json")); curves = json.load(open(rd / f"curves_{phase}.json"))
    out = []
    for stem in sorted(gt_phase):
        gts = gt_phase[stem]["boxes"]
        pr = list(zip(boxes.get(stem, []), curves.get(stem, [])))
        pr.sort(key=lambda t: -t[0][4])
        E = energy(str(ds.files[stem])); R = signed(str(ds.files[stem]))
        used = [False] * len(gts)
        for b, c in pr:
            cb = clip_box(b[:4], IMG, IMG)
            ious = [box_iou(cb, g) for g in gts]
            bi, bj = 0.0, -1
            for j, v in enumerate(ious):
                if not used[j] and v > bi:
                    bi, bj = v, j
            tp = bi >= 0.5
            if tp:
                used[bj] = True
            bm, bc = box_feats(E, b)
            co, cc, cv = curve_feats(E, c)
            alt = max(curve_feats(E, [c[0], c[1], c[2] * k, c[3], c[4]])[0] for k in (0.6, 1.6))   # 同顶点、同范围、错 slope
            cs_, sb = coherence_feats(R, c)
            sb_alt = max(coherence_feats(R, [c[0], c[1], c[2] * k, c[3]])[1] for k in (0.6, 1.6))
            out.append(dict(stem=stem, box=b[:4], s1=float(b[4]), tp=tp, maxiou=max(ious) if ious else 0.0,
                            box_mean=bm, box_contrast=bc, curve_on=co, curve_contrast=cc, curve_cov=cv, curve_shape=co - alt,
                            curve_stack=cs_, curve_semb=sb, semb_shape=sb - sb_alt))
    return out


def as_preds(cands, scores):
    d = {}
    for c, s in zip(cands, scores):
        d.setdefault(c["stem"], []).append([*c["box"], float(s)])
    return d


def recall_at_p(scores, tps, n_gt, p0):
    o = np.argsort(-scores, kind="stable")
    tp = np.cumsum(tps[o]); k = np.arange(1, len(o) + 1)
    ok = tp / k >= p0
    return float(tp[ok].max() / n_gt) if ok.any() else 0.0


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def design(cands, names, mu=None, sd=None):
    cols = [logit(np.array([c["s1"] for c in cands]))] + [np.array([c[n] for c in cands]) for n in names]
    X = np.column_stack(cols)
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd, mu, sd


def paired(a, b):
    d = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(0)
    bs = np.array([rng.choice(d, len(d)).mean() for _ in range(10000)])
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] {int((d > 0).sum())}/{int((d == 0).sum())}/{int((d < 0).sum())}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="curve_local")
    ap.add_argument("--datasets", default=str(REV / "shared" / "datasets"))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    args = ap.parse_args()
    DS = Path(args.datasets)
    gt = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}
    dsv = {f: tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "val") for f in range(5)}
    dst = {f: tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "test") for f in range(5)}

    res = {k: {m: [] for m in ("AP50", "R@P", "F1")} for k in SETS}
    aucs = {n: [] for n in FEATS["box"] + FEATS["curve"] + FEATS["coh"]}
    aucs_c = {n: [] for n in FEATS["box"] + FEATS["curve"] + FEATS["coh"]}
    def pooled_eval(cands_by_fold, phase, scores_by_fold):
        """5 折合并（collect 按图匹配，所以按 fold 分开传）。"""
        S, Tp, n = [], [], 0
        for f in range(5):
            a, b, m = collect(as_preds(cands_by_fold[f], scores_by_fold[f]), gt[f][phase]); S.append(a); Tp.append(b); n += m
        return np.concatenate(S), np.concatenate(Tp), n

    for s in args.seeds:
        Vf, Tf, V, T = {}, {}, [], []
        for f in range(5):
            rd = HERE / "runs" / "ds2" / args.exp / f"f{f}_seed{s}"
            Vf[f] = candidates(rd, dsv[f], "val", gt[f]["val"]); Tf[f] = candidates(rd, dst[f], "test", gt[f]["test"])
            V += Vf[f]; T += Tf[f]

        # AUC：低分 TP vs 高分背景 FP（阈值 = stage 1 合并验证集选的）
        sv, tv, n_v = pooled_eval(Vf, "val", {f: [c["s1"] for c in Vf[f]] for f in range(5)})
        conf, _ = select_conf(sv, tv, n_v)
        pos = [c for c in T if c["tp"] and c["s1"] < conf]
        neg = [c for c in T if not c["tp"] and c["s1"] >= conf and c["maxiou"] < 0.1]
        for n in aucs:
            y = [1] * len(pos) + [0] * len(neg)
            aucs[n].append(roc_auc_score(y, [c[n] for c in pos] + [c[n] for c in neg]))
        # 全部候选里 TP vs FP，在 stage 1 分数相近的候选间比（分数分 5 档，档内 AUC 平均）
        sc = np.array([c["s1"] for c in T]); edges = np.quantile(sc, np.linspace(0, 1, 6))
        for n in aucs_c:
            vals = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                grp = [c for c in T if lo <= c["s1"] <= hi]
                y = [c["tp"] for c in grp]
                if 0 < sum(y) < len(y):
                    vals.append(roc_auc_score(y, [c[n] for c in grp]))
            aucs_c[n].append(np.mean(vals))

        # 重新打分
        for k, names in SETS.items():
            Xv, mu, sd = design(V, names)
            yv = np.array([c["tp"] for c in V])
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Xv, yv)
            newv = {f: lr.predict_proba(design(Vf[f], names, mu, sd)[0])[:, 1] for f in range(5)}
            newt = {f: lr.predict_proba(design(Tf[f], names, mu, sd)[0])[:, 1] for f in range(5)}
            a, b, n1 = pooled_eval(Vf, "val", newv)
            cf, _ = select_conf(a, b, n1)
            a, b, n2 = pooled_eval(Tf, "test", newt)
            res[k]["AP50"].append(ap50(a, b, n2)); res[k]["R@P"].append(recall_at_p(a, b, n2, P_TARGET))
            res[k]["F1"].append(prf_at(a, b, n2, cf)["F1"])
        print(f"seed {s}: n_pos(低分TP)={len(pos)} n_neg(高分背景FP)={len(neg)}  " +
              "  ".join(f"{k.split()[0]} AP50 {res[k]['AP50'][-1]:.3f}" for k in SETS), flush=True)

    lines = [f"# 可分性探针：{args.exp} 的候选，框不变，只重新打分（{len(args.seeds)} seeds）", "",
             "## 1. AUC：分数低于阈值的 TP vs 阈值以上的背景 FP（IoU < 0.1）", "",
             "| 特征 | AUC 均值 | seed 间范围 |", "|---|---|---|"]
    for n, v in aucs.items():
        lines.append(f"| {n} | {np.mean(v):.3f} | {np.min(v):.3f}–{np.max(v):.3f} |")
    lines += ["", "## 2. AUC：stage 1 分数相近的候选之间 TP vs FP（按分数 5 等分，档内 AUC 平均）", "",
              "| 特征 | AUC 均值 | seed 间范围 |", "|---|---|---|"]
    for n, v in aucs_c.items():
        lines.append(f"| {n} | {np.mean(v):.3f} | {np.min(v):.3f}–{np.max(v):.3f} |")
    lines += ["", f"## 3. 重新打分（验证集拟合 logistic 回归，测试集评估；R@P = precision ≥ {P_TARGET} 时的最大 recall）", "",
              "| 特征集 | AP50 | R@P | F1@验证集阈值 |", "|---|---|---|---|"]
    for k in SETS:
        lines.append(f"| {k} | {np.mean(res[k]['AP50']):.3f} | {np.mean(res[k]['R@P']):.3f} | {np.mean(res[k]['F1']):.3f} |")
    lines += ["", "| A → B | ΔAP50 | ΔR@P | ΔF1 |", "|---|---|---|---|"]
    K = list(SETS)
    for a, b in [(K[0], K[1]), (K[0], K[2]), (K[0], K[3]), (K[0], K[6]), (K[1], K[2]), (K[1], K[3]), (K[1], K[4]), (K[1], K[5]),
                 (K[1], K[6]), (K[1], K[7])]:
        lines.append(f"| {a} → {b} | {paired(res[a]['AP50'], res[b]['AP50'])} | {paired(res[a]['R@P'], res[b]['R@P'])} | "
                     f"{paired(res[a]['F1'], res[b]['F1'])} |")
    txt = "\n".join(lines)
    print(txt)
    (HERE / "results" / f"r2_probe_{args.exp}.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
