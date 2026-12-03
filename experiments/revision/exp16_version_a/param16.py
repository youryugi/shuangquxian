"""实验 16 补充 ③：双曲线参数精度 —— band 训练的模型 + fit 给出的顶点和 slope，是否比"由框推"更准（在 v2 工作副本里运行，只读）。

    python param16.py            # → results/param16.md（+ results/param16.json）

做法（每个设置、每个 seed、5 折合并）：
  目标 = 测试集里能匹配到 HBAT band 对象的 GT 框（hyperbola_to_bbox(obj, (W, H)) 与 GT 框 IoU > 0.9，贪心一对一，
         同 exp6_band_read/train_read.band_of_boxes，但用真实图像尺寸）。分层：o = cap_span_to_bottom(normalize_obj(obj))，
         half = span / 2；x_vertex <= 0 或 >= W → single_wing；否则 x_vertex ± half 出左右边界 → truncated；其余 full。
  估计 = 该 arm 的网络（fit 的来源）里分数 ≥ 0.1（= fit 缓存的下限 min(SEED_GRID)）、（裁到图内后）与 GT 框 IoU ≥ 0.5 的检测中
         分数最高的一个；读它在拟合缓存 runs/cache/fit/<来源>/<t>/f<fold>_seed<seed>_test.json 里的双曲线
         （t = chosen.json 里 <来源>_fitbox 的 config[0]）。缓存的键 = 检测在 cache/<来源>/.../dets_test.json 里的序号；
         值 = None（拟合失败）或 {xv, yv, slope, box, ...}，都在网络输入坐标（224）里
         （infer_bandbox.fits_for → fit_hyperbola.fit_image 把**未裁剪**的检测框乘 scale 后当种子）。
  框几何对照 = make_boxarc_masks.box_to_curve（伪 band 用的同一规则，224 输入坐标）：
         主对照 = 作用在同一个匹配检测的**原始（未裁剪）框**上，也就是 fit 拿到的那个种子框；
         另报裁到图内的框（"_c"，只作参照）和 GT 框（上限，不是方法）。
  GT 参数换到输入坐标：x_vertex·sx、y_vertex·sy；slope = a / b、a = y_vertex，均匀缩放下不变（两个数据集 sx = sy）。
指标：顶点误差（欧氏距离，输入 px）中位数、深度误差 |Δy| 中位数、slope 误差 = exp(median |log(s_pred / s_gt)|)、
      slope 在 ±15% 内的比例（在有估计的目标里算）、覆盖率 = 有估计的目标 / 目标。每个 seed 5 折合并算一次，再对 seed 取均值。
配对：按 seed 配对，每个 seed 只在两边都有估计的目标上算中位数（"共同目标"），Δ = 方法 − 对照。
      seed CI = aggregate_cv.paired（只反映训练 seed 的波动，测试目标固定）；
      目标 CI = 按目标的整群 bootstrap（同一次重抽样用于所有 seed，重算"各 seed 中位数差的均值"），反映测试目标的抽样不确定性；
      两层 CI（目标和 seed 同时重抽）写进 JSON。分层结论以目标 CI 为准。少于 MIN_STRAT_N 个目标的分层（单翼）只作个例，不做配对。
敏感性：匹配规则换成 shared/evaluate.py 式的贪心一对一（分数高的检测先挑剩下 GT 里 IoU 最高的），只对关键配对重算。
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # 只读缓存，不碰 GPU

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(HERE))
import abl16  # noqa: E402  (eval_v2 → evaluate / infer_bandbox；aggregate_cv.paired)
from make_boxarc_masks import box_to_curve, hbat  # noqa: E402

v2, ev, ib, paired = abl16.v2, abl16.ev, abl16.v2.ib, abl16.paired
R16, R12, S0, S1 = abl16.R16, abl16.R12, abl16.S0, abl16.S1
IMG = 224
SMIN = float(min(ib.SEED_GRID))           # fit 缓存只给分数 ≥ 0.1 的检测拟合
IOU_DET = 0.5
N_BOOT = 2000                             # 目标 bootstrap 次数
MIN_STRAT_N = 10                          # 少于这么多目标的分层只作个例（不做配对、不给 CI）
STRATA = ("full", "truncated", "single_wing")
SNAME = {"all": "全部", "full": "完整", "truncated": "截断", "single_wing": "单翼"}
MET = ("apex", "depth", "slope_pct", "w15")

# (id, 标题, 数据集, 前缀, 类别, seeds, 原 concat 各组所在 runs)
SETTINGS = [
    ("ds2", "数据集 2（seed 10–19，主设置）", "ds2", "c_", None, S1, R16),
    ("ds1", "数据集 1 新标注，pipe（seed 0–9）", "ds1", "d1_s224_", "pipe", S0, R12),
    ("ds1old", "数据集 1 旧标注（seed 10–19）", "ds1old", "d1old_", None, S1, R16),
]
# fit 的 arm：(id, 名称, key)；off_* 在数据集 1 新标注上来自实验 12
FIT_ARMS = [
    ("A", "版本 A：读图器 + band + fit", "ba_pbtr_band"),
    ("main", "论文主方法：原 concat + band + fit", "off_band"),
    ("rbm", "读图器 + box-mask + fit", "ba_pbtr_boxmask"),
    ("run", "读图器 + 不监督 + fit", "ba_pbtr_unsup"),
    ("cbm", "原 concat + box-mask + fit", "off_boxmask"),
    ("rpb", "读图器 + 伪 band（框反推）+ fit", "ba_pbtr_boxarc"),
    ("cpb", "原 concat + 伪 band（框反推）+ fit", "ba_orig_boxarc"),
]
# 框几何：(id, 名称, 用哪个 arm 的匹配检测框（None = GT 框）, "raw" 原始框 / "clip" 裁到图内)
GEO_ARMS = [
    ("geoA", "框几何：版本 A 网络的检测框（原始框 = fit 的种子框）→ box_to_curve", "A", "raw"),
    ("geoM", "框几何：论文主方法网络的检测框（原始框）→ box_to_curve", "main", "raw"),
    ("geoRBM", "框几何：读图器 box-mask 网络的检测框（原始框）→ box_to_curve", "rbm", "raw"),
    ("geoCBM", "框几何：原 concat box-mask 网络的检测框（原始框）→ box_to_curve", "cbm", "raw"),
    ("geoA_c", "框几何：版本 A 网络的检测框（裁到图内，参照）→ box_to_curve", "A", "clip"),
    ("geoM_c", "框几何：论文主方法网络的检测框（裁到图内，参照）→ box_to_curve", "main", "clip"),
    ("geoRBM_c", "框几何：读图器 box-mask 网络的检测框（裁到图内，参照）→ box_to_curve", "rbm", "clip"),
    ("geoCBM_c", "框几何：原 concat box-mask 网络的检测框（裁到图内，参照）→ box_to_curve", "cbm", "clip"),
    ("geoGT", "框几何：真实框 → box_to_curve（上限，非方法）", None, None),
]
NAME = {g[0]: g[1] for g in FIT_ARMS + GEO_ARMS}
SHORT = {"A": "版本 A", "main": "论文主方法", "rbm": "读图器 box-mask + fit", "run": "读图器不监督 + fit", "cbm": "concat box-mask + fit",
         "rpb": "读图器伪 band + fit", "cpb": "concat 伪 band + fit",
         "geoA": "框几何（版本 A 的原始框）", "geoM": "框几何（主方法的原始框）",
         "geoRBM": "框几何（读图器 box-mask 的原始框）", "geoCBM": "框几何（concat box-mask 的原始框）",
         "geoA_c": "框几何（版本 A 的框，裁剪）", "geoM_c": "框几何（主方法的框，裁剪）",
         "geoRBM_c": "框几何（读图器 box-mask 的框，裁剪）", "geoCBM_c": "框几何（concat box-mask 的框，裁剪）",
         "geoGT": "框几何（真实框，上限）"}
# 配对：(方法, 对照)，Δ = 方法 − 对照
PAIRS = [("A", "geoA"), ("A", "geoA_c"), ("A", "geoRBM"), ("A", "geoRBM_c"), ("A", "rpb"), ("A", "geoGT"), ("A", "rbm"), ("A", "run"),
         ("A", "main"), ("main", "geoM"), ("main", "geoM_c"), ("main", "geoCBM"), ("main", "geoCBM_c"), ("main", "cpb"), ("main", "cbm")]
KEY_PAIRS = [("A", "geoA"), ("A", "geoA_c"), ("A", "geoRBM"), ("A", "rpb"), ("main", "geoM"), ("main", "geoM_c"), ("main", "geoCBM"),
             ("main", "cpb")]
VERDICT_PAIRS = [("A", "geoA"), ("main", "geoM"), ("A", "geoRBM"), ("A", "rpb"), ("main", "cpb")]
SENS_PAIRS = [("A", "geoA"), ("main", "geoM")]
# 必须复现的已知 F1（results/ablation.md）
KNOWN = {"ds2": {"off_band_fitbox": .568, "ba_pbtr_band": .508, "ba_pbtr_band_fitbox": .607, "ba_pbtr_boxmask_fitbox": .496,
                 "ba_pbtr_unsup_fitbox": .526},
         "ds1": {"off_band_fitbox": .460, "ba_pbtr_band_fitbox": .483},
         "ds1old": {"ba_pbtr_band_fitbox": .601, "ba_pbtr_boxmask_fitbox": .607}}


def base_of(key, off_runs):
    return off_runs if key.startswith("off_") else R16


# ───────────────────────── GT 目标与分层 ─────────────────────────
_HB = {}


def hbat_ann(ds):
    if ds not in _HB:
        man = json.load(open(v2.DATA / f"{ds}_f0_s100_hbatbox" / "manifest.json", encoding="utf-8"))
        for f in range(1, 5):
            assert json.load(open(v2.DATA / f"{ds}_f{f}_s100_hbatbox" / "manifest.json", encoding="utf-8"))["hbat_json"] == man["hbat_json"]
        _HB[ds] = json.load(open(man["hbat_json"], encoding="utf-8"))
    return _HB[ds]


def band_of_boxes(boxes, objs, size):
    """同 exp6_band_read/train_read.band_of_boxes（band 推出的框与 GT 框 IoU > 0.9，贪心一对一），用真实图像尺寸。"""
    out, used = [None] * len(boxes), set()
    for o in objs:
        hb = hbat.hyperbola_to_bbox(o, size)
        if hb is None:
            continue
        h = [hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"]]
        best, bj = 0.0, -1
        for j, b in enumerate(boxes):
            if j not in used:
                v = ev.box_iou(h, b)
                if v > best:
                    best, bj = v, j
        if best > 0.9:
            used.add(bj); out[bj] = o
    return out


def stratum_of(obj, W, H):
    o = hbat.cap_span_to_bottom(hbat.normalize_obj(obj), (W, H))
    xv, half = o["x_vertex"], o["span"] / 2.0
    if xv <= 0 or xv >= W:
        return "single_wing"
    if xv - half < 0 or xv + half > W:
        return "truncated"
    return "full"


def targets(ds, cat):
    """测试集目标（5 折合并，与 seed 无关）。每个 GT 框一条；no_band 的只计数。"""
    ann = hbat_ann(ds)
    T, counts = [], {s: 0 for s in STRATA + ("no_band", "apex_above", "slope_def_break")}
    for f in range(5):
        for stem, r in v2.gt(ds, f)["test"].items():
            if cat is not None and r.get("category") != cat:
                continue
            W, H = r["width"], r["height"]
            objs = [o for o in (ann.get(r["band_key"]) or [] if r.get("band_key") else []) if o.get("x_vertex") is not None]
            ob = band_of_boxes(r["boxes"], objs, (W, H))
            sx, sy = IMG / W, IMG / H
            assert abs(sx - sy) < 1e-12, (ds, stem, W, H)         # 均匀缩放：slope 不变
            for gi, (b, o) in enumerate(zip(r["boxes"], ob)):
                if o is None:
                    counts["no_band"] += 1
                    continue
                st = stratum_of(o, W, H)
                counts[st] += 1
                n = hbat.normalize_obj(o)
                counts["apex_above"] += n["y_vertex"] < 0
                counts["slope_def_break"] += abs(n["y_vertex"]) >= 1 > abs(n["y_vertex"] * sy)    # a = max(1, |y_v|) 缩放后被截到 1
                T.append({"fold": f, "stem": stem, "gi": gi, "stratum": st, "W": W, "H": H, "scale": sx, "box": list(b),
                          "img_boxes": r["boxes"],
                          "gt": (n["x_vertex"] * sx, n["y_vertex"] * sy, float(n["slope"])),
                          "obj": {k: n[k] for k in ("x_vertex", "y_vertex", "slope", "span", "thickness")}})
    return T, counts


# ───────────────────────── 估计 ─────────────────────────
def arm_available(ds, pre, key, seeds, off_runs):
    base = base_of(key, off_runs)
    cj = base / f"bandbox_{ds}" / "chosen.json"
    if not cj.exists():
        return None, f"缺 {cj.relative_to(REV)}"
    ch = json.load(open(cj, encoding="utf-8")).get(f"{pre}{key}_fitbox")
    if ch is None:
        return None, f"chosen.json 里没有 {pre}{key}_fitbox（训练 / 选参未完成）"
    assert ch["source_exp"] == pre + key, ch
    t = ch["config"][0]
    miss = [(f, s) for f in range(5) for s in seeds
            if not (base / "cache" / "fit" / f"{pre}{key}" / str(t) / f"f{f}_seed{s}_test.json").exists()
            or not (base / "cache" / f"{pre}{key}" / f"f{f}_seed{s}" / "dets_test.json").exists()
            or not (base / "cache" / f"{pre}{key}" / f"f{f}_seed{s}" / "meta_test.json").exists()
            or not (base / ds / f"{pre}{key}_fitbox" / f"f{f}_seed{s}" / "preds_test.json").exists()
            or not (base / ds / f"{pre}{key}" / f"f{f}_seed{s}" / "preds_test.json").exists()]
    if miss:
        return None, f"拟合缓存 / run 输出缺 {len(miss)} 个 (fold, seed)"
    return {"base": base, "exp": pre + key, "t": t, "config": ch["config"]}, None


def load_run(av, f, s):
    cd = av["base"] / "cache" / av["exp"] / f"f{f}_seed{s}"
    dets = json.load(open(cd / "dets_test.json"))
    metas = json.load(open(cd / "meta_test.json"))
    fits = json.load(open(av["base"] / "cache" / "fit" / av["exp"] / str(av["t"]) / f"f{f}_seed{s}_test.json"))
    return dets, metas, fits


def match_det(dets, box, W, H):
    """规格的匹配：分数 ≥ SMIN、裁到图内后与 GT 框 IoU ≥ 0.5 的检测中分数最高的（同分取序号小的）。
    返回 (序号, 原始框, 裁剪框)，原图坐标；没有则 (None, None, None)。"""
    bi, bs, braw, bclip = None, -1.0, None, None
    for i, d in enumerate(dets):
        if d[4] < SMIN:
            continue
        c = ev.clip_box(d, float(W), float(H))
        if ev.box_iou(c[:4], box) >= IOU_DET and d[4] > bs:
            bi, bs, braw, bclip = i, d[4], list(d[:4]), c[:4]
    return bi, braw, bclip


def match_greedy(dets, gts, W, H):
    """敏感性：shared/evaluate.py.match_image 式的贪心一对一（检测按分数降序、稳定排序；每个检测挑剩下 GT 里 IoU 最高的，≥ 0.5 才算）。
    只用分数 ≥ SMIN 的检测（更低分的没有拟合）。返回 {GT 序号: (检测序号, 原始框, 裁剪框)}。"""
    order = sorted([i for i, d in enumerate(dets) if d[4] >= SMIN], key=lambda i: -dets[i][4])
    out = {}
    for i in order:
        c = ev.clip_box(dets[i], float(W), float(H))
        bi, bj = 0.0, -1
        for j, g in enumerate(gts):
            if j in out:
                continue
            v = ev.box_iou(c, g)
            if v > bi:
                bi, bj = v, j
        if bj >= 0 and bi >= IOU_DET:
            out[bj] = (i, list(dets[i][:4]), c[:4])
    return out


def geo_est(box_in):
    xv, yv, s, _, _ = box_to_curve(box_in)
    return (xv, yv, s)


def estimates(T, avs, seeds, mode="best"):
    """E[arm][seed] = (N, 3) 数组（无估计为 nan）；S[arm][seed] = 状态（0 无匹配检测 / 1 有检测无拟合 / 2 有拟合）；
    MI[arm][seed] = 匹配检测的序号（−1 = 无）；RAW / CLIP[arm][seed][k] = 匹配检测框（输入坐标）；FB = fit 框。"""
    E, S, MI, RAW, CLIP, FB = {}, {}, {}, {}, {}, {}
    by_fold = {f: [k for k, t in enumerate(T) if t["fold"] == f] for f in range(5)}
    for arm, av in avs.items():
        E[arm], S[arm], MI[arm], RAW[arm], CLIP[arm], FB[arm] = {}, {}, {}, {}, {}, {}
        for s in seeds:
            e = np.full((len(T), 3), np.nan); st = np.zeros(len(T), int); mi = np.full(len(T), -1)
            raw = [None] * len(T); clp = [None] * len(T); fb = [None] * len(T)
            for f in range(5):
                dets, metas, fits = load_run(av, f, s)
                gmap = {}
                for k in by_fold[f]:
                    t = T[k]
                    m = metas[t["stem"]]
                    assert abs(m["scale"][0] - t["scale"]) < 1e-9 and abs(m["scale"][1] - t["scale"]) < 1e-9, (arm, t["stem"], m)
                    dd = dets.get(t["stem"], [])
                    if mode == "best":
                        i, br, bc = match_det(dd, t["box"], t["W"], t["H"])
                    else:
                        if t["stem"] not in gmap:
                            gmap[t["stem"]] = match_greedy(dd, t["img_boxes"], t["W"], t["H"])
                        i, br, bc = gmap[t["stem"]].get(t["gi"], (None, None, None))
                    if i is None:
                        continue
                    mi[k] = i
                    raw[k] = [c * t["scale"] for c in br]; clp[k] = [c * t["scale"] for c in bc]
                    fit = fits.get(t["stem"], {}).get(str(i))
                    st[k] = 1
                    if fit is not None:
                        st[k] = 2
                        e[k] = (fit["xv"], fit["yv"], fit["slope"]); fb[k] = fit["box"]
            E[arm][s], S[arm][s], MI[arm][s], RAW[arm][s], CLIP[arm][s], FB[arm][s] = e, st, mi, raw, clp, fb
    for arm, _, src, kind in GEO_ARMS:
        if src is not None and src not in avs:
            continue
        E[arm], S[arm] = {}, {}
        for s in seeds:
            e = np.full((len(T), 3), np.nan); st = np.zeros(len(T), int)
            for k, t in enumerate(T):
                b = [c * t["scale"] for c in t["box"]] if src is None else (RAW if kind == "raw" else CLIP)[src][s][k]
                if b is not None:
                    e[k] = geo_est(b); st[k] = 2
            E[arm][s], S[arm][s] = e, st
    return E, S, MI, RAW, CLIP, FB


def reproduce_fitbox(ds, av, seeds):
    """自检：用同一份检测缓存 + 拟合缓存 + chosen 参数，重算 <来源>_fitbox 的 preds_test.json（应逐位相同）；
    同时比较检测缓存与网络 run 的 preds_test.json。"""
    t, s_seed, mode, nms_thr = av["config"]
    d_fit = d_net = 0.0
    n = 0
    for s in seeds:
        for f in range(5):
            dets, metas, fits = load_run(av, f, s)
            ref = json.load(open(av["base"] / ds / f"{av['exp']}_fitbox" / f"f{f}_seed{s}" / "preds_test.json"))
            net = json.load(open(av["base"] / ds / av["exp"] / f"f{f}_seed{s}" / "preds_test.json"))
            assert set(ref) == set(dets) == set(net), av["exp"]
            for stem, d in dets.items():
                out = ib.nms(ib.apply_fits(d, fits[stem], metas[stem]["scale"], s_seed, mode), nms_thr)
                a, b = np.array(out, float).reshape(-1, 5), np.array(ref[stem], float).reshape(-1, 5)
                d_fit = max(d_fit, np.inf if a.shape != b.shape else float(np.abs(a - b).max(initial=0)))
                a, b = np.array(d, float).reshape(-1, 5), np.array(net[stem], float).reshape(-1, 5)
                d_net = max(d_net, np.inf if a.shape != b.shape else float(np.abs(a - b).max(initial=0)))
                n += 1
    return {"ds": ds, "exp": av["exp"], "t": t, "config": av["config"], "n_images": n, "max_diff_fitbox": d_fit, "max_diff_net": d_net}


def gt_band_fit_check(ds, T):
    """约定自检：真实 band 掩码（缩到 224，最近邻）+ GT 框当种子，跑同一个 fit_seed（fold 0 的全部目标）。
    fit 的 (xv, yv, slope) 与 HBAT 参数是同一套定义的话，误差应只有像素 / slope 网格量化那么大。"""
    import cv2
    import fit_hyperbola
    fit_hyperbola.configure_slopes("ds2" if ds == "ds2" else "ds1")
    ap, lr, n_fit, n = {"full": [], "truncated": [], "single_wing": []}, {"full": [], "truncated": [], "single_wing": []}, 0, 0
    for t in T:
        if t["fold"] != 0:
            continue
        m = cv2.imread(str(v2.DATA / f"{ds}_f0_s100_hbatbox" / "masks_band" / "test" / f"{t['stem']}.png"), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127
        f = fit_hyperbola.fit_seed(m, [c * t["scale"] for c in t["box"]])
        n += 1
        if f is None:
            continue
        n_fit += 1
        g = t["gt"]
        ap[t["stratum"]].append(math.hypot(f["xv"] - g[0], f["yv"] - g[1])); lr[t["stratum"]].append(abs(math.log(f["slope"] / g[2])))
    med = lambda x: float(np.median(x)) if x else np.nan  # noqa: E731
    return {"ds": ds, "gtfit_n": n, "gtfit_n_fit": n_fit, **{f"gtfit_apex_{k}": med(v) for k, v in ap.items()},
            **{f"gtfit_slope_{k}": (math.exp(med(v)) if v else np.nan) for k, v in lr.items()},
            "gtfit_n_full": len(ap["full"]), "gtfit_n_trunc": len(ap["truncated"])}


# ───────────────────────── 指标 ─────────────────────────
def errors(e, T):
    g = np.array([t["gt"] for t in T])
    apex = np.hypot(e[:, 0] - g[:, 0], e[:, 1] - g[:, 1])
    depth = np.abs(e[:, 1] - g[:, 1])
    lr = np.abs(np.log(e[:, 2] / g[:, 2]))
    w15 = np.abs(e[:, 2] / g[:, 2] - 1.0) <= 0.15
    return apex, depth, lr, w15


def summary(e, sel):
    """sel：参与的目标（布尔）；只在其中有估计的目标上算误差。"""
    ok = sel & ~np.isnan(e["apex"])
    n = int(ok.sum())
    if n == 0:
        return {"n": int(sel.sum()), "n_est": 0, "cov": 0.0 if sel.sum() else np.nan, "apex": np.nan, "depth": np.nan,
                "slope_pct": np.nan, "w15": np.nan}
    return {"n": int(sel.sum()), "n_est": n, "cov": n / sel.sum(), "apex": float(np.median(e["apex"][ok])),
            "depth": float(np.median(e["depth"][ok])), "slope_pct": float((math.exp(np.median(e["lr"][ok])) - 1) * 100),
            "w15": float(e["w15"][ok].mean())}


def row_nanmedian(X):
    """逐行中位数，忽略 nan（与 np.median 一样，偶数个取中间两个的平均）；整行 nan → nan。"""
    m = (~np.isnan(X)).sum(1)
    S = np.sort(X, axis=1)                       # nan 排在最后
    r = np.arange(len(X))
    lo, hi = np.maximum((m - 1) // 2, 0), np.maximum(m // 2, 0)
    out = (S[r, lo] + S[r, hi]) / 2.0
    out[m == 0] = np.nan
    return out


def per_seed_stat(ERRs, k, R):
    """ERRs = 一个 arm 一个 seed、分层内目标的误差（非共同目标已置 nan）；R = (B, n) 重抽样下标。
    返回 (B,) 个统计量，单位与配对表一致。"""
    if k == "apex" or k == "depth":
        return row_nanmedian(ERRs[k][R])
    if k == "slope_pct":
        return (np.exp(row_nanmedian(ERRs["lr"][R])) - 1.0) * 100.0
    return np.nanmean(ERRs["w15f"][R], axis=1) * 100.0


def boot_pair(ERR, a, c, sel, seeds, B=N_BOOT, rng_seed=0):
    """目标整群 bootstrap：同一次目标重抽样用于全部 seed，统计量 = 各 seed 在共同目标上的（方法 − 对照）之差的均值。
    另给两层 bootstrap（目标和 seed 同时重抽）。返回 {指标: {"point", "target_ci", "two_level_ci"}}。"""
    idx = np.where(sel)[0]
    n, nS = len(idx), len(seeds)
    rng = np.random.default_rng(rng_seed)
    R = np.vstack([np.arange(n)[None], rng.integers(0, n, (B, n))])     # 第 0 行 = 原样本
    SR = rng.integers(0, nS, (B, nS))
    D = {k: np.full((nS, B + 1), np.nan) for k in MET}
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)   # 某次重抽样里某 seed 没有共同目标 → nan，下面按 nan 跳过
    for si, s in enumerate(seeds):
        com = ~np.isnan(ERR[a][s]["apex"][idx]) & ~np.isnan(ERR[c][s]["apex"][idx])
        if not com.any():
            continue
        ea, ec = {}, {}
        for src, dst in ((ERR[a][s], ea), (ERR[c][s], ec)):
            for k in ("apex", "depth", "lr"):
                dst[k] = np.where(com, src[k][idx], np.nan)
            dst["w15f"] = np.where(com, src["w15"][idx].astype(float), np.nan)
        for k in MET:
            D[k][si] = per_seed_stat(ea, k, R) - per_seed_stat(ec, k, R)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for k in MET:
            point = float(np.nanmean(D[k][:, 0]))
            tb = np.nanmean(D[k][:, 1:], axis=0)
            two = np.nanmean(D[k][:, 1:][SR.T, np.arange(B)], axis=0)
            out[k] = {"point": point, "target_ci": [float(np.nanpercentile(tb, 2.5)), float(np.nanpercentile(tb, 97.5))],
                      "two_level_ci": [float(np.nanpercentile(two, 2.5)), float(np.nanpercentile(two, 97.5))]}
    return out


def fmt(x, nd=2, pct=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x * 100:.0f}%" if pct else f"{x:.{nd}f}"


def clean(o):
    """NaN / inf → None，numpy 标量 → Python 数，便于写标准 JSON。"""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    return o


def pcell(p, lower_better):
    better = p["losses"] if lower_better else p["wins"]
    worse = p["wins"] if lower_better else p["losses"]
    return f"{p['delta_mean']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]，{better}/{worse}"


def tcell(b):
    return f"[{b['target_ci'][0]:+.2f}, {b['target_ci'][1]:+.2f}]"


def _side(ci):
    return "M" if ci[1] < 0 else ("C" if ci[0] > 0 else "=")


def verdict(b):
    """误差越小越好的指标。两种 CI（目标 / 两层）都在 0 的同一侧 → 明确；只有一种过 → "边缘"；都跨 0 → 分不出。"""
    t, w = _side(b["target_ci"]), _side(b["two_level_ci"])
    lab = {"M": "方法更好", "C": "对照更好"}
    if t == w:
        return lab.get(t, "分不出")
    s = t if t != "=" else w
    if "=" not in (t, w):                     # 两种 CI 方向相反（实际不会出现）
        return "矛盾"
    return f"{lab[s]}（边缘：只过{'目标' if t != '=' else '两层'} CI）"


def vcell(b, unit):
    return (f"{verdict(b)}：{b['point']:+.2f} {unit}，目标 [{b['target_ci'][0]:+.2f}, {b['target_ci'][1]:+.2f}]，"
            f"两层 [{b['two_level_ci'][0]:+.2f}, {b['two_level_ci'][1]:+.2f}]")


def paired_rows(ERR, a, c, sel, seeds):
    """各 seed 共同目标上的指标 → (paired 结果, 共同目标数列表)；不足 3 个 seed 返回 None。"""
    va, vc, nc = {k: [] for k in MET}, {k: [] for k in MET}, []
    for s in seeds:
        sl = sel & ~np.isnan(ERR[a][s]["apex"]) & ~np.isnan(ERR[c][s]["apex"])
        if sl.sum() == 0:
            continue
        ma, mc = summary(ERR[a][s], sl), summary(ERR[c][s], sl)
        nc.append(int(sl.sum()))
        for k in MET:
            va[k].append(ma[k] * (100 if k == "w15" else 1)); vc[k].append(mc[k] * (100 if k == "w15" else 1))
    if len(nc) < 3:
        return None, nc
    return {k: paired(vc[k], va[k]) for k in MET}, nc


# ───────────────────────── 主流程 ─────────────────────────
def main():
    out_json = {}
    L = ["# 实验 16 补充 ③：双曲线参数精度（顶点、slope）", "",
         "问题：band 训练的模型 + fit 输出的顶点（深度）和 slope（与波速有关），是否比\"由框推出来的\"更准？这是框本身给不了的输出。", "",
         "- 目标：测试集里能匹配到 HBAT band 对象的 GT 框（band 推出的框与 GT 框 IoU > 0.9，贪心一对一）；按 band 是否出左右边界分 完整 / 截断 / 单翼（顶点在图外）。",
         "- 估计：各 arm 自己网络里分数 ≥ 0.1、（裁到图内后）与 GT 框 IoU ≥ 0.5 的分数最高的检测，读它在拟合缓存里的双曲线（band 阈值 t = 该 arm 的 chosen.json）。"
         "这条匹配规则按目标各自挑，不是 evaluate.py 的一对一匹配；一对一的敏感性见文末。",
         "- 框几何对照：伪 band 用的同一条 box_to_curve 规则（顶点 = 框上边中点下 th/2，slope 由框高与半宽解出）。"
         "**主对照作用在同一个匹配检测的原始框上**（未裁剪，正是 fit 拿到的种子框；网络常把截断目标的框画出图像）；"
         "裁到图内的框（\"裁剪\"）只作参照：裁剪会移动框中心、缩窄框，在截断目标上不公平地拖累框几何。另报作用在 GT 框上的上限。",
         "- 坐标：都在网络输入坐标（224 px）里；数据集 1 的 GT 参数 × 0.35。slope = a / b（a = 顶点深度）均匀缩放下不变。",
         "- 指标：每个 seed 5 折合并后取中位数，再对 seed 求均值。slope 误差 = exp(median |log(s_pred / s_gt)|) − 1；±15% 比例与误差只在有估计的目标里算，覆盖率另列。",
         f"- 配对：按 seed 配对，每个 seed 只在两边都有估计的目标上算中位数；Δ = 方法 − 对照。\"seed CI\" 与 \"好/差\"（方法更好 / 更差的 seed 数）"
         f"都只反映训练 seed 的波动——每个 seed 评的是**同一批**测试目标；\"目标 CI\" = 按目标整群 bootstrap（{N_BOOT} 次，同一次重抽样用于全部 seed），"
         "反映测试目标的抽样不确定性。**分层结论以目标 CI 为准。**",
         f"- 少于 {MIN_STRAT_N} 个目标的分层（单翼：数据集 2 只有 2 个）只列逐 arm 数值作个例，不做配对、不给 CI。", ""]
    checks, f1_rows, sanity_rows, key_rows, verdict_rows, sens_rows, share_rows, ci_ratio = [], [], [], [], [], [], [], []
    pb_missing = False
    blocks = []
    for sid, title, ds, pre, cat, seeds, off_runs in SETTINGS:
        T, counts = targets(ds, cat)
        avs, skipped = {}, []
        for arm, name, key in FIT_ARMS:
            av, why = arm_available(ds, pre, key, seeds, off_runs)
            if av is None:
                skipped.append(f"{name}：{why}")
                pb_missing |= arm in ("rpb", "cpb")
            else:
                avs[arm] = av
        nchk = len(checks)
        for av in avs.values():
            checks.append(reproduce_fitbox(ds, av, seeds))
        E, S, MI, RAW, CLIP, FB = estimates(T, avs, seeds)
        arms = [g[0] for g in FIT_ARMS + GEO_ARMS if g[0] in E]
        strata_sel = {"all": np.ones(len(T), bool)}
        strata_sel.update({st: np.array([t["stratum"] == st for t in T]) for st in STRATA})
        ERR = {a: {s: dict(zip(("apex", "depth", "lr", "w15"), errors(E[a][s], T))) for s in seeds} for a in arms}
        M = {a: {st: [summary(ERR[a][s], strata_sel[st]) for s in seeds] for st in strata_sel} for a in arms}
        mean = lambda a, st, k: float(np.nanmean([m[k] for m in M[a][st]])) if any(not np.isnan(m[k]) for m in M[a][st]) else np.nan  # noqa: E731

        B = [f"## {title}", ""]
        B += ["测试目标（5 折合并）：", "", "| 完整 | 截断 | 单翼 | 有 band 合计 | 无 band（不计） | 其中顶点在图像上方（y < 0，按规则仍归入上面三层） |",
              "|---|---|---|---|---|---|",
              f"| {counts['full']} | {counts['truncated']} | {counts['single_wing']} | {len(T)} | {counts['no_band']} | {counts['apex_above']} |", ""]
        if skipped:
            B += ["跳过：" + "；".join(skipped), ""]
        # 覆盖：有匹配检测、其中有拟合；匹配检测框超出图像的比例
        B += ["| arm | band 阈值 t | 有匹配检测（IoU ≥ 0.5，分数 ≥ 0.1） | 其中有拟合 | 覆盖率 | 匹配检测框超出图像：全部 / 完整 / 截断 |", "|---|---|---|---|---|---|"]
        for a in arms:
            if a in avs:
                det = np.mean([(S[a][s] >= 1).mean() for s in seeds]); fit = np.mean([(S[a][s] == 2).sum() / max(1, (S[a][s] >= 1).sum()) for s in seeds])
                outs = {}
                for st in ("all", "full", "truncated"):
                    o = [any(abs(r - c) > 1e-9 for r, c in zip(RAW[a][s][k], CLIP[a][s][k])) for s in seeds for k in range(len(T))
                         if RAW[a][s][k] is not None and strata_sel[st][k]]
                    outs[st] = float(np.mean(o)) if o else np.nan
                B.append(f"| {NAME[a]} | {avs[a]['t']} | {det:.3f} | {fit:.3f} | {np.mean([(S[a][s] == 2).mean() for s in seeds]):.3f} | "
                         f"{fmt(outs['all'], pct=True)} / {fmt(outs['full'], pct=True)} / {fmt(outs['truncated'], pct=True)} |")
        B.append("")
        for st in ("all",) + STRATA:
            nt = int(strata_sel[st].sum())
            if nt == 0:
                continue
            note = "——个例，不作结论" if st != "all" and nt < MIN_STRAT_N else ""
            B += [f"### {SNAME[st]}（{nt} 个目标{note}）", "", "| arm | 覆盖率 | 顶点误差 px（中位数） | 深度误差 px | slope 误差（×） | slope 在 ±15% 内 |", "|---|---|---|---|---|---|"]
            for a in arms:
                sp = mean(a, st, "slope_pct")
                B.append(f"| {NAME[a]} | {fmt(mean(a, st, 'cov'), 3)} | {fmt(mean(a, st, 'apex'))} | {fmt(mean(a, st, 'depth'))} | "
                         f"{'—' if np.isnan(sp) else f'×{1 + sp / 100:.3f}'} | {fmt(mean(a, st, 'w15'), pct=True)} |")
            B.append("")
        # 配对
        B += [f"### 配对比较（共同目标上；Δ = 方法 − 对照；顶点 / 深度 px，slope 误差与 ±15% 比例为百分点；单元格 = Δ [seed CI]，好/差；"
              f"目标 CI 另列；单翼不足 {MIN_STRAT_N} 个目标，不列）", "",
              "| 方法 vs 对照 | 分层 | 共同目标 / seed | Δ顶点误差 | 目标 CI | Δ深度误差 | 目标 CI | Δslope 误差（百分点） | 目标 CI | Δ±15% 内比例（百分点） | 目标 CI |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        PJ = {}
        for a, c in PAIRS:
            if a not in E or c not in E:
                if a in E:
                    B.append(f"| {SHORT[a]} vs {SHORT[c]} | — | （缺） | | | | | | | | |")
                continue
            for st in ("all",) + STRATA:
                if st != "all" and strata_sel[st].sum() < MIN_STRAT_N:
                    continue
                ps, nc = paired_rows(ERR, a, c, strata_sel[st], seeds)
                if ps is None:
                    continue
                bt = boot_pair(ERR, a, c, strata_sel[st], seeds)
                for k in MET:
                    assert abs(bt[k]["point"] - ps[k]["delta_mean"]) < 1e-6, (a, c, st, k, bt[k]["point"], ps[k]["delta_mean"])
                PJ[f"{a}-{c}-{st}"] = {"n_seeds": len(nc), "n_common_mean": float(np.mean(nc)), **ps,
                                       "target_boot": {k: {kk: bt[k][kk] for kk in ("target_ci", "two_level_ci")} for k in MET}}
                miss = "" if len(nc) == len(seeds) else f"（{len(nc)} seeds）"
                B.append(f"| {SHORT[a]} vs {SHORT[c]} | {SNAME[st]} | {np.mean(nc):.1f}{miss} | {pcell(ps['apex'], True)} | {tcell(bt['apex'])} | "
                         f"{pcell(ps['depth'], True)} | {tcell(bt['depth'])} | {pcell(ps['slope_pct'], True)} | {tcell(bt['slope_pct'])} | "
                         f"{pcell(ps['w15'], False)} | {tcell(bt['w15'])} |")
                for k in ("apex", "slope_pct"):
                    wt = bt[k]["target_ci"][1] - bt[k]["target_ci"][0]
                    if wt > 0:
                        ci_ratio.append(((bt[k]["two_level_ci"][1] - bt[k]["two_level_ci"][0]) / wt,
                                         wt / max(1e-9, ps[k]["ci95"][1] - ps[k]["ci95"][0]),
                                         _side(bt[k]["target_ci"]) != _side(bt[k]["two_level_ci"])))
                if st in ("all", "full", "truncated") and (a, c) in KEY_PAIRS:
                    key_rows.append((KEY_PAIRS.index((a, c)), sid, st, f"| {sid} | {SNAME[st]} | {SHORT[a]} vs {SHORT[c]} | {np.mean(nc):.1f}{miss} | "
                                    f"{ps['apex']['mean_B']:.2f} / {ps['apex']['mean_A']:.2f} | {pcell(ps['apex'], True)} | {tcell(bt['apex'])} | "
                                    f"×{1 + ps['slope_pct']['mean_B'] / 100:.3f} / ×{1 + ps['slope_pct']['mean_A'] / 100:.3f} | "
                                    f"{pcell(ps['slope_pct'], True)} | {tcell(bt['slope_pct'])} |"))
                if st in ("all", "full", "truncated") and (a, c) in VERDICT_PAIRS:
                    verdict_rows.append((VERDICT_PAIRS.index((a, c)), sid, st,
                                         f"| {sid} | {SNAME[st]} | {SHORT[a]} vs {SHORT[c]} | {np.mean(nc):.1f} | "
                                         f"{vcell(bt['apex'], 'px')} | {vcell(bt['slope_pct'], '点')} |"))
        B.append("")
        # 敏感性：一对一匹配（只算关键配对）
        sens_av = {a: avs[a] for a in ("A", "main") if a in avs}
        if sens_av:
            Eg, _, MIg, _, _, _ = estimates(T, sens_av, seeds, mode="greedy")
            ERRg = {a: {s: dict(zip(("apex", "depth", "lr", "w15"), errors(Eg[a][s], T))) for s in seeds} for a in Eg}
            for a, c in SENS_PAIRS:
                if a not in Eg or c not in Eg:
                    continue
                for st in ("all", "full", "truncated"):
                    p0, _ = paired_rows(ERR, a, c, strata_sel[st], seeds)
                    p1, _ = paired_rows(ERRg, a, c, strata_sel[st], seeds)
                    if p0 is None or p1 is None:
                        continue
                    sens_rows.append(f"| {sid} | {SNAME[st]} | {SHORT[a]} vs {SHORT[c]} | {p0['apex']['delta_mean']:+.2f} → {p1['apex']['delta_mean']:+.2f} | "
                                     f"{p0['slope_pct']['delta_mean']:+.2f} → {p1['slope_pct']['delta_mean']:+.2f} |")
            # 规格匹配下，一个检测同时匹配给两个目标的比例
            for a in sens_av:
                sh, tot = 0, 0
                for s in seeds:
                    keys = [(T[k]["fold"], T[k]["stem"], int(MI[a][s][k])) for k in range(len(T)) if MI[a][s][k] >= 0]
                    cnt = Counter(keys)
                    sh += sum(v for v in cnt.values() if v > 1); tot += len(keys)
                share_rows.append(f"| {sid} | {SHORT[a]} | {tot} | {sh} | {sh / max(1, tot):.1%} |")
        # 复现已知 F1
        for k, v in KNOWN.get(sid, {}).items():
            base = off_runs if k.split("_fitbox")[0] in ("off_band", "off_boxmask") else R16
            f1 = float(np.mean([abl16.seed_metrics(base, ds, pre + k, s, cat)["F1"] for s in seeds]))
            f1_rows.append((title, k, v, f1))
        # 抽查：版本 A 的前几个有拟合的目标（第一个 seed）+ 两个非完整目标
        if "A" in E:
            s = seeds[0]
            picks = [k for k in range(len(T)) if S["A"][s][k] == 2]
            picks = list(dict.fromkeys(picks[:4] + [k for k in picks if T[k]["stratum"] != "full"][:2]))
            for k in picks:
                t = T[k]; e = E["A"][s][k]; g = E["geoA"][s][k]
                gb = [round(c * t["scale"], 1) for c in t["box"]]
                fb = [round(c, 1) for c in FB["A"][s][k]]
                rb = [round(c, 1) for c in RAW["A"][s][k]]
                sanity_rows.append(f"| {sid} | f{t['fold']} seed{s} {t['stem'][:18]} #{t['gi']} | {SNAME[t['stratum']]} | "
                                   f"({t['gt'][0]:.1f}, {t['gt'][1]:.1f}, {t['gt'][2]:.2f}) | ({e[0]:.1f}, {e[1]:.1f}, {e[2]:.2f}) | "
                                   f"({g[0]:.1f}, {g[1]:.1f}, {g[2]:.2f}) | {gb} | {rb} | {fb} | {ev.box_iou(gb, fb):.2f} |")
        # 坐标一致性：版本 A 的 fit 框与 GT 框的 IoU、真实框几何在完整目标上的顶点误差
        if "A" in E:
            ious = [ev.box_iou([c * T[k]["scale"] for c in T[k]["box"]], FB["A"][s][k]) for s in seeds for k in range(len(T)) if S["A"][s][k] == 2]
            gfull = mean("geoGT", "full", "apex") if counts["full"] else np.nan
            checks.append({"ds": ds, "fit_box_vs_gt_iou_median": float(np.median(ious)), "geoGT_full_apex_median": gfull,
                           "slope_def_break": counts["slope_def_break"]})
        checks.append(gt_band_fit_check(ds, T))
        out_json[sid] = {"counts": counts, "skipped": skipped, "fit_checks": checks[nchk:],
                         "metrics": {a: {st: M[a][st] for st in M[a]} for a in arms}, "pairs": PJ}
        blocks += B
        print(f"{sid} done: {len(T)} targets, arms {arms}", flush=True)

    order = {s[0]: i for i, s in enumerate(SETTINGS)}
    sto = {"all": 0, "full": 1, "truncated": 2}
    # 结论（按目标 CI）
    L += ["## 结论（按 bootstrap CI 判定；框几何对照 = 同一网络的原始检测框 → box_to_curve）", "",
          "| 设置 | 分层 | 方法 vs 对照 | 共同目标 / seed | 顶点误差（Δ px） | slope 误差（Δ 百分点） |", "|---|---|---|---|---|---|"]
    L += [r for _, _, _, r in sorted(verdict_rows, key=lambda x: (x[0], order[x[1]], sto[x[2]]))]
    L += ["", "判定：目标 CI（只重抽测试目标）和两层 CI（目标与 seed 同时重抽）都在 0 的同一侧 → \"方法更好\" / \"对照更好\"；"
          "只有一种过 → 标\"边缘\"；都跨 0 → \"分不出\"。slope 差以百分点计（slope 误差 = ×(1 + 百分点/100)）。", ""]
    # 要点：关键配对（共同目标上）
    L += ["## 要点：方法 vs 只用框（共同目标上，均值 over seeds）", "",
          "| 设置 | 分层 | 方法 vs 对照 | 共同目标 / seed | 顶点误差 px：方法 / 对照 | Δ顶点 [seed CI]，好/差 | 目标 CI | slope 误差：方法 / 对照 | "
          "Δslope 误差（百分点）[seed CI]，好/差 | 目标 CI |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    L += [r for _, _, _, r in sorted(key_rows, key=lambda x: (order[x[1]], sto[x[2]], x[0]))]
    rat = np.array(ci_ratio, float) if ci_ratio else np.zeros((0, 3))
    L += ["", "读法：Δ < 0 = 方法误差更小；\"好/差\" = 在同一批测试目标上方法更好 / 更差的 seed 数（不含目标抽样）。"
          "\"原始框\"行是主对照（fit 拿到的同一个种子框）；\"裁剪\"行只作参照，在截断目标上明显偏向方法。"
          + ("伪 band + fit 有缺的组（见各设置的\"跳过\"），它们的 chosen.json、拟合缓存和 run 输出齐了之后重跑本脚本即可补上。" if pb_missing else ""), "",
          (f"CI 宽度（全部配对 × 分层的顶点与 slope，共 {len(rat)} 个）：目标 CI 是 seed CI 的 {np.median(rat[:, 1]):.1f} 倍（中位数，范围 {rat[:, 1].min():.1f}–{rat[:, 1].max():.1f}；"
           f"小于 1 的是 seed 波动大的组，如不监督 + fit）；两层 CI 是目标 CI 的 {np.median(rat[:, 0]):.2f} 倍（{rat[:, 0].min():.2f}–{rat[:, 0].max():.2f}）。"
           f"全部配对里有 {int(rat[:, 2].sum())} 处目标 CI 与两层 CI 的判定不同（都是目标 CI 刚好不跨 0、两层 CI 跨 0），结论表里这类格子标为\"边缘\"。" if len(rat) else ""), "",
          "注意：HBAT 框本身由双曲线推出（hyperbola_to_bbox），所以完整目标上\"真实框 → 曲线\"几乎可逆（上限行）；"
          "方法与框几何的差别主要来自检测框自身的误差。box-mask + fit 的参数没有意义（填实的框里任何曲线都\"被支持\"），"
          "公平的 box-mask 对照是\"框几何（box-mask 网络的检测框）\"。", ""]
    # 自检
    L += ["## 自检", "", "已知 F1（results/ablation.md）是否复现（同一 seed 集、同一评测）：", "", "| 设置 | 组 | 已知 | 本脚本 | 一致 |", "|---|---|---|---|---|"]
    for title, k, v, f1 in f1_rows:
        L.append(f"| {title} | {k} | {v:.3f} | {f1:.4f} | {'是' if round(f1, 3) == v else '**否**'} |")
    L += ["", "用检测缓存 + 拟合缓存 + chosen 参数重算各 arm 的 _fitbox 输出，与 run 目录里的 preds_test.json 比（确认检测序号与阈值 t 对得上）；"
          "检测缓存与网络 run 的 preds_test.json 比：", "",
          "| 数据集 | 来源 | chosen (t, s_seed, mode, NMS) | 图数 | fitbox 最大差 | 网络输出最大差 |", "|---|---|---|---|---|---|"]
    for c in checks:
        if "exp" in c:
            L.append(f"| {c['ds']} | {c['exp']} | {tuple(c['config'])} | {c['n_images']} | {c['max_diff_fitbox']:.1e} | {c['max_diff_net']:.1e} |")
    L += ["", "坐标一致性：", "", "| 数据集 | 版本 A 的 fit 框与 GT 框 IoU 中位数 | 真实框几何在完整目标上的顶点误差中位数 px | 缩放后 slope 定义失效的目标数（a = max(1, abs(y_v)) 被截到 1） |", "|---|---|---|---|"]
    for c in checks:
        if "fit_box_vs_gt_iou_median" in c:
            L.append(f"| {c['ds']} | {c['fit_box_vs_gt_iou_median']:.3f} | {fmt(c['geoGT_full_apex_median'])} | {c['slope_def_break']} |")
    L += ["", "fit 框只取被 band 支持的那一段（方法的 fitbox 输出再与检测框取 union / blend），所以与 GT 框的 IoU 偏低，不代表坐标错位。", "",
          "约定自检：真实 band 掩码 + GT 框当种子，跑同一个 fit（fold 0 的全部目标）。误差应接近像素 / slope 网格量化：", "",
          "| 数据集 | 目标数 | 有拟合 | 顶点误差中位数 px：完整 / 截断 | slope 误差：完整 / 截断 |", "|---|---|---|---|---|"]
    for c in checks:
        if "gtfit_n" in c:
            L.append(f"| {c['ds']} | {c['gtfit_n']} | {c['gtfit_n_fit']} | {fmt(c['gtfit_apex_full'])}（{c['gtfit_n_full']}）/ {fmt(c['gtfit_apex_truncated'])}（{c['gtfit_n_trunc']}） | "
                     f"×{fmt(c['gtfit_slope_full'], 3)} / ×{fmt(c['gtfit_slope_truncated'], 3)} |")
    L += ["", "抽查（输入坐标；参数 = (顶点 x, 顶点 y, slope)；框 = (x1, y1, x2, y2)；框几何用原始检测框）：", "",
          "| 数据集 | 目标 | 分层 | GT 参数 | 版本 A fit | 框几何（同一原始检测框） | GT 框 | 原始检测框 | fit 框 | fit 框与 GT 框 IoU |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    L += sanity_rows + [""]
    L += ["说明：fit 只沿检测框附近搜索顶点（x：框中心 ± 0.5 框宽；y：框上边 −8 px 起），slope 是离散网格（相邻格 ×1.16，最大量化误差约 ±8%）；"
          "单翼目标的顶点在图外，fit 和框几何都只能把顶点放在框内。", ""]
    L += ["敏感性：匹配规则换成 evaluate.py 式的贪心一对一（Δ 均值 over seeds：规格匹配 → 一对一，原始框对照）：", "",
          "| 设置 | 分层 | 方法 vs 对照 | Δ顶点 px | Δslope 误差（百分点） |", "|---|---|---|---|---|"]
    L += sens_rows + ["", "规格匹配下同一个检测被两个以上目标共用的比例（所有 seed 合计）：", "",
                      "| 设置 | 网络 | 有匹配检测的目标 | 其中检测被共用 | 比例 |", "|---|---|---|---|---|"]
    L += share_rows + [""]
    L += blocks
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "param16.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(clean(out_json), open(HERE / "results" / "param16.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
