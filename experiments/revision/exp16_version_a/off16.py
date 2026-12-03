"""实验 16 补充：换官方框、换 IoU 阈值重新评分（只读 runs，只用 CPU；在 v2 工作副本里运行）。

    python off16.py            # → results/off16.md, results/off16.json

问题：HBAT 框由 band 推出，fit 也沿 band 扩框；论文主方法 / 版本 A 的优势是不是因为 GT 框和解码器共用同一套双曲线几何？
GT 三种：
  hbat          gt_boxes.json（所有主表用的）
  official      gt_boxes_official.json（数据集 2 原始框；数据集 1 来自 roboflow OBB 的外接框）
  official_ign  官方框，另把没配上官方框的 HBAT 框当忽略区域（与官方框按 IoU 贪心一对一配对后多出来的 HBAT 框；
                预测没配上官方框、但与某个未用的忽略框 IoU ≥ 阈值时，既不算 TP 也不算 FP），用来把"目标划分不同"和"框的几何不同"分开。
                数据集 2 上这些多出来的 HBAT 框全部落在官方框里：官方有时把一簇双曲线标成一个成组框，HBAT 逐条标；
                所以它控制的是框的粒度（成组 vs 逐条），不是官方漏标（gt_compare 里算了重叠 / 包含比例，见输出）。
IoU 0.3 / 0.5 / 0.7。每个 (GT, IoU)：阈值在合并验证集上用同一 GT、同一 IoU 选（全部类别），测试集按类别筛；AP 用同一 IoU。
其余口径与 abl16.py / eval_v2.seed_metrics 相同（seed、runs 位置、配对 bootstrap）。数据集 1 旧标注只报目标数，不评分（原因见输出）。
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import abl16  # noqa: E402  (同时把 exp12_split_v2 / exp1_basic / shared 加进 sys.path)

v2, ev, paired = abl16.v2, abl16.ev, abl16.paired
R16, R12, DATA = abl16.R16, abl16.R12, v2.DATA
sys.path.insert(0, str(HERE.parents[2] / "tools" / "annotation"))
import hbat  # noqa: E402

JOBS = 6
GTS = ("hbat", "official", "official_ign")
GT_NAME = {"hbat": "HBAT 框", "official": "官方框", "official_ign": "官方框 + 忽略没配上的 HBAT 框"}
GT_SHORT = {"hbat": "HBAT", "official": "官方", "official_ign": "官方+忽略"}
IOUS = (0.3, 0.5, 0.7)
_S = {(s[1], s[3]): s for s in abl16.SETTINGS}
# (标题, 数据集, 前缀, 类别, seeds, 原 concat 各组所在 runs)
SETTINGS = [("数据集 2（主，seed 10–19）", *_S[("ds2", None)][1:]),
            ("数据集 1 新标注，pipe（次，seed 0–9）", *_S[("ds1", "pipe")][1:])]
ARMS = [
    ("off_none", "无注意力"),
    ("off_band", "原 concat + band，无 fit"),
    ("off_band_fitbox", "论文主方法（原 concat + band + fit）"),
    ("off_boxmask_bandbox_nms", "原 concat + box-mask + Voronoi"),
    ("ba_pbtr_band", "版本 A 网络（读图器 + band，无 fit）"),
    ("ba_pbtr_band_fitbox", "版本 A（读图器 + band + fit）"),
    ("ba_pbtr_unsup_fitbox", "读图器 + 不监督 + fit"),
    ("ba_pbtr_boxmask_fitbox", "读图器 + box-mask + fit"),
    ("ba_pbtr_boxmask_bandbox_nms", "读图器 + box-mask + Voronoi"),
    ("ba_orig_boxarc_fitbox", "原 concat + 伪 band + fit"),
    ("ba_pbtr_boxarc_fitbox", "读图器 + 伪 band + fit"),
]
NAME = dict(ARMS)
# 配对 (A, B, 说明)，Δ = B − A
PAIRS = [
    ("off_none", "off_band_fitbox", "论文主方法 − 无注意力"),
    ("off_boxmask_bandbox_nms", "off_band_fitbox", "论文主方法 − 原 concat box-mask + Voronoi"),
    ("off_band", "off_band_fitbox", "fit 的增益（原 concat + band）"),
    ("ba_pbtr_band", "ba_pbtr_band_fitbox", "fit 的增益（读图器 + band）"),
    ("off_band_fitbox", "ba_pbtr_band_fitbox", "版本 A − 论文主方法"),
    ("ba_pbtr_unsup_fitbox", "ba_pbtr_band_fitbox", "版本 A − 读图器不监督 + fit"),
    ("ba_pbtr_boxmask_fitbox", "ba_pbtr_band_fitbox", "版本 A − 读图器 box-mask + fit"),
    ("ba_pbtr_boxmask_bandbox_nms", "ba_pbtr_band_fitbox", "版本 A − 读图器 box-mask + Voronoi"),
    ("off_boxmask_bandbox_nms", "ba_pbtr_band_fitbox", "版本 A − 原 concat box-mask + Voronoi"),
    ("ba_pbtr_boxarc_fitbox", "ba_pbtr_band_fitbox", "手工 band − 伪 band（读图器，都加 fit）"),
    ("ba_orig_boxarc_fitbox", "off_band_fitbox", "手工 band − 伪 band（原 concat，都加 fit）"),
]
# 必须复现的已知数（测试 F1，HBAT 框、IoU 0.5；来自 results/ablation.md 与 exp12 v2.md）
KNOWN = [("ds2", None, "off_none", .464), ("ds2", None, "off_band_fitbox", .568), ("ds2", None, "ba_pbtr_band", .508),
         ("ds2", None, "ba_pbtr_band_fitbox", .607), ("ds2", None, "ba_pbtr_boxmask_fitbox", .496),
         ("ds2", None, "ba_pbtr_unsup_fitbox", .526), ("ds1", "pipe", "off_none", .374), ("ds1", "pipe", "off_band_fitbox", .460),
         ("ds1", "pipe", "ba_pbtr_band_fitbox", .483), ("ds1", "pipe", "off_boxmask_bandbox_nms", .384),
         ("ds1old", None, "ba_pbtr_band_fitbox", .601), ("ds1old", None, "ba_pbtr_boxmask_fitbox", .607)]
KNOWN_PAIRS = [("ds2", None, "off_band_fitbox", "ba_pbtr_band_fitbox", "+0.040 [+0.025, +0.055]，10/0"),
               ("ds2", None, "ba_pbtr_boxmask_fitbox", "ba_pbtr_band_fitbox", "+0.112 [+0.094, +0.128]，10/0"),
               ("ds1", "pipe", "off_band_fitbox", "ba_pbtr_band_fitbox", "+0.023 [+0.006, +0.037]，9/1"),
               ("ds1", "pipe", "ba_pbtr_boxmask_fitbox", "ba_pbtr_band_fitbox", "+0.052 [+0.030, +0.078]，9/1"),
               ("ds1", "pipe", "off_boxmask_bandbox_nms", "off_band_fitbox", "+0.076 [+0.054, +0.102]，10/0")]


# ----------------------------------------------------------------------------- GT
def pair_boxes(A, B):
    """A、B 两组框按 IoU 从大到小贪心一对一配对（IoU > 0）。返回 [(i, j, iou)]。"""
    cand = sorted(((ev.box_iou(a, b), i, j) for i, a in enumerate(A) for j, b in enumerate(B)), reverse=True)
    ua, ub, out = set(), set(), []
    for v, i, j in cand:
        if v <= 0:
            break
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j); out.append((i, j, v))
    return out


_G = {}


def gts(ds, f):
    """{"hbat": gt_boxes.json, "official": gt_boxes_official.json, "ign": {phase: {stem: 没配上官方框的 HBAT 框}}}。"""
    if (ds, f) not in _G:
        d = DATA / f"{ds}_f{f}_s100_hbatbox"
        hb = v2.gt(ds, f)
        off = json.load(open(d / "gt_boxes_official.json", encoding="utf-8"))
        ign = {}
        for ph in ("val", "test"):
            assert set(hb[ph]) == set(off[ph]), (ds, f, ph)
            ign[ph] = {}
            for s, r in hb[ph].items():
                o = off[ph][s]
                assert (o.get("category"), o["width"], o["height"]) == (r.get("category"), r["width"], r["height"]), (ds, s)
                used = {i for i, _, _ in pair_boxes(r["boxes"], o["boxes"])}
                ign[ph][s] = [b for i, b in enumerate(r["boxes"]) if i not in used]
        _G[(ds, f)] = {"hbat": hb, "official": off, "ign": ign}
    return _G[(ds, f)]


def by_cat(d, cat):
    return d if cat is None else {s: r for s, r in d.items() if r.get("category") == cat}


def collect_ign(pred_dict, gt_dict, ign_dict, iou_thr):
    """与 evaluate.collect 同一套匹配（裁剪到图内、按分数排序、贪心一对一、IoU ≥ 阈值），
    另加忽略框：没配上 GT 的预测若与某个未用的忽略框 IoU ≥ 阈值，就丢掉（不计 TP / FP），每个忽略框只吸收一个预测。"""
    scores, tps, n_gt = [], [], 0
    for stem, item in gt_dict.items():
        g, ig = item["boxes"], ign_dict.get(stem, [])
        preds = pred_dict.get(stem, [])
        w, h = item.get("width"), item.get("height")
        if w and h:
            preds = [ev.clip_box(p, float(w), float(h)) for p in preds]
        mg, mi = [False] * len(g), [False] * len(ig)
        for p in sorted(preds, key=lambda p: -p[4]):
            bi, bj = 0.0, -1
            for j, b in enumerate(g):
                if not mg[j]:
                    v = ev.box_iou(p, b)
                    if v > bi:
                        bi, bj = v, j
            if bj >= 0 and bi >= iou_thr:
                mg[bj] = True; scores.append(p[4]); tps.append(True)
                continue
            bi, bj = 0.0, -1
            for j, b in enumerate(ig):
                if not mi[j]:
                    v = ev.box_iou(p, b)
                    if v > bi:
                        bi, bj = v, j
            if bj >= 0 and bi >= iou_thr:
                mi[bj] = True
                continue
            scores.append(p[4]); tps.append(False)
        n_gt += len(g)
    return np.asarray(scores, dtype=float), np.asarray(tps, dtype=bool), n_gt


# ----------------------------------------------------------------------------- runs
def run_base(key, off_runs):
    return off_runs if key.startswith("off_") else R16


def available(ds, pre, key, seeds, off_runs):
    """所有折、所有 seed 的预测都在；解码后的组（_fitbox / _bandbox_nms）还要求 build 已把它写进 chosen.json（build 最后一步）。"""
    base = run_base(key, off_runs)
    if key.endswith(("_fitbox", "_bandbox_nms")):
        p = base / f"bandbox_{ds}" / "chosen.json"
        if not p.exists() or pre + key not in json.load(open(p, encoding="utf-8")):
            return False
    return all((base / ds / f"{pre}{key}" / f"f{f}_seed{s}" / n).exists()
               for f in range(5) for s in seeds for n in ("preds_val.json", "preds_test.json"))


def task(args):
    si, key, seed = args
    _, ds, pre, cat, _, off_runs = SETTINGS[si]
    base, exp = run_base(key, off_runs), pre + key
    acc = {(g, t): [[], [], 0, [], [], 0] for g in GTS for t in IOUS}
    n_check, boxes = 0, []
    for f in range(5):
        rd = base / ds / exp / f"f{f}_seed{seed}"
        P = {"val": json.load(open(rd / "preds_val.json")), "test": json.load(open(rd / "preds_test.json"))}
        G = gts(ds, f)
        for s, rec in by_cat(G["hbat"]["test"], cat).items():     # 测试集预测（裁剪到图内），算框尺寸用
            boxes += [ev.clip_box(p, float(rec["width"]), float(rec["height"])) for p in P["test"].get(s, [])]
        for ph, k0 in (("val", 0), ("test", 3)):
            c = None if ph == "val" else cat
            for g in GTS:
                gd = by_cat(G["hbat" if g == "hbat" else "official"][ph], c)
                for t in IOUS:
                    if g == "official_ign":
                        a, b, n = collect_ign(P[ph], gd, G["ign"][ph], t)
                    else:
                        a, b, n = ev.collect(P[ph], gd, iou_thr=t)
                        a2, b2, n2 = collect_ign(P[ph], gd, {}, t)    # 自检：不给忽略框时与 evaluate.collect 逐个相同
                        assert n2 == n and np.array_equal(a, a2) and np.array_equal(b, b2), (exp, seed, f, ph, g, t)
                        n_check += 1
                    x = acc[(g, t)]
                    x[k0].append(a); x[k0 + 1].append(b); x[k0 + 2] += n
    out = {}
    for (g, t), (sv, tv, nv, st, tt, nt) in acc.items():
        conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
        st, tt = np.concatenate(st), np.concatenate(tt)
        m = ev.prf_at(st, tt, nt, conf)
        out[f"{g}@{t}"] = {"F1": m["F1"], "P": m["P"], "R": m["R"], "TP": m["TP"], "FP": m["FP"], "FN": m["FN"],
                           "AP": float(ev.ap50(st, tt, nt)), "conf": conf, "n_gt": nt, "n_pred_test": int(len(st))}
    conf = out["hbat@0.5"]["conf"]                  # 主表的工作点（HBAT 框、IoU 0.5 选的阈值）上保留的框
    wh = np.array([[p[2] - p[0], p[3] - p[1]] for p in boxes if p[4] >= conf]).reshape(-1, 2)
    out["size"] = {"w": float(np.median(wh[:, 0])), "h": float(np.median(wh[:, 1])), "n": int(len(wh))}
    v2.RUNS = base
    ref = v2.seed_metrics(ds, exp, seed, cat)      # 主表用的函数，HBAT 框、IoU 0.5
    return si, key, seed, out, ref, n_check


# ----------------------------------------------------------------------------- GT 对比与分层
_ANN = {}


def annotations(ds, f):
    p = json.load(open(DATA / f"{ds}_f{f}_s100_hbatbox" / "manifest.json", encoding="utf-8"))["hbat_json"]
    if p not in _ANN:
        _ANN[p] = json.load(open(p, encoding="utf-8"))
    return _ANN[p]


def strata(rec, ann):
    """每个 GT（HBAT）框的分层：full / truncated / single_wing / no_band（规则见任务说明，各脚本一致）。"""
    W, H = rec["width"], rec["height"]
    key = rec.get("band_key")
    objs = []
    for o in (ann.get(key, []) if key else []):
        o = hbat.normalize_obj(o)
        if hbat.has_band(o) and o.get("x_vertex") is not None and o.get("y_vertex") is not None:
            objs.append(hbat.cap_span_to_bottom(o, (W, H)))
    boxes = rec["boxes"]
    match, used = [None] * len(boxes), set()
    for o in objs:                                   # = exp6_band_read/train_read.band_of_boxes，图像尺寸用真实的 (W, H)
        hb = hbat.hyperbola_to_bbox(o, (W, H))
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
            used.add(bj); match[bj] = o
    out = []
    for o in match:
        if o is None:
            out.append("no_band")
            continue
        o = hbat.cap_span_to_bottom(hbat.normalize_obj(o), (W, H))
        xv, half = o["x_vertex"], o["span"] / 2.0
        if xv <= 0 or xv >= W:
            out.append("single_wing")
        elif xv - half < 0 or xv + half > W:
            out.append("truncated")
        else:
            out.append("full")
    return out


STRATA = ("full", "truncated", "single_wing", "no_band")


def inside(a, b):
    """框 a 的面积有多大比例落在框 b 里。"""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    ar = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / ar if ar > 0 else 0.0


def gt_compare(ds, cat):
    """测试集（5 折合并）HBAT 框与官方框的对比、天花板（把 HBAT 框当分数为 1 的预测，用官方框评分）、分层计数。
    另算：没配上的框与对方框的重叠 / 包含（区分"漏标"和"成组框 vs 逐条框"），每个官方框框住几条 HBAT 双曲线
    （HBAT 框 > 50% 面积在官方框内），以及配对后的宽 / 高 / 面积比（不拿两个未配对的整体分布比宽窄）。"""
    r = {"imgs": 0, "hbat": 0, "off": 0, "ious": [], "hbat_only": 0, "off_only": 0, "wh_hbat": [], "wh_off": [],
         "ho_cont": [], "ho_maxiou": [], "oo_maxiou": [], "K": [], "wh_off_single": [], "wh_off_group": [],
         "pair_wr": [], "pair_hr": [], "pair_ar": [], "pair_single": [],
         "ceil": {(g, t): [0, 0, 0] for g in ("official", "official_ign") for t in IOUS},
         "strata": {s: {"n": 0, "iou>=0.5": 0, "iou<0.5": 0, "hbat_only": 0} for s in STRATA}}
    wh = lambda b: [b[2] - b[0], b[3] - b[1]]  # noqa: E731
    for f in range(5):
        G = gts(ds, f)
        ann = annotations(ds, f)
        test = by_cat(G["hbat"]["test"], cat)
        off = by_cat(G["official"]["test"], cat)
        for s, rec in test.items():
            H_, O_ = rec["boxes"], off[s]["boxes"]
            pr = pair_boxes(H_, O_)
            r["imgs"] += 1; r["hbat"] += len(H_); r["off"] += len(O_)
            r["wh_hbat"] += [wh(b) for b in H_]; r["wh_off"] += [wh(b) for b in O_]
            r["ious"] += [v for _, _, v in pr]
            r["hbat_only"] += len(H_) - len(pr); r["off_only"] += len(O_) - len(pr)
            K = [sum(inside(b, ob) > 0.5 for b in H_) for ob in O_]
            r["K"] += K
            r["wh_off_single"] += [wh(ob) for ob, k in zip(O_, K) if k <= 1]
            r["wh_off_group"] += [wh(ob) for ob, k in zip(O_, K) if k >= 2]
            pi, pj = {i for i, _, _ in pr}, {j for _, j, _ in pr}
            for i, b in enumerate(H_):
                if i not in pi:
                    r["ho_cont"].append(max((inside(b, ob) for ob in O_), default=0.0))
                    r["ho_maxiou"].append(max((ev.box_iou(b, ob) for ob in O_), default=0.0))
            for j, ob in enumerate(O_):
                if j not in pj:
                    r["oo_maxiou"].append(max((ev.box_iou(ob, b) for b in H_), default=0.0))
            for i, j, _ in pr:
                (hw, hh), (ow, oh) = wh(H_[i]), wh(O_[j])
                r["pair_wr"].append(ow / hw); r["pair_hr"].append(oh / hh); r["pair_ar"].append(ow * oh / (hw * hh))
                r["pair_single"].append(K[j] <= 1)
            best = {i: v for i, _, v in pr}
            for i, st in enumerate(strata(rec, ann)):
                d = r["strata"][st]
                d["n"] += 1
                d["hbat_only" if i not in best else "iou>=0.5" if best[i] >= 0.5 else "iou<0.5"] += 1
        preds = {s: [list(b) + [1.0] for b in rec["boxes"]] for s, rec in test.items()}
        for t in IOUS:
            for g in ("official", "official_ign"):
                a, b, n = (ev.collect(preds, off, iou_thr=t) if g == "official" else collect_ign(preds, off, G["ign"]["test"], t))
                x = r["ceil"][(g, t)]
                x[0] += int(b.sum()); x[1] += int(len(b)); x[2] += n
    return r


def gsum(c):
    """gt_compare 结果的摘要数（.md 和 .json 共用）。"""
    med = lambda x: float(np.median(np.array(x), axis=0)) if len(x) else float("nan")  # noqa: E731
    mwh = lambda x: [float(v) for v in np.median(np.array(x), axis=0)] if len(x) else [float("nan")] * 2  # noqa: E731
    cont, ar, single = np.array(c["ho_cont"]), np.array(c["pair_ar"]), np.array(c["pair_single"], bool)
    return {"ho_n": len(c["ho_cont"]), "ho_zero": int(sum(v == 0 for v in c["ho_maxiou"])),
            "ho_iou>=0.3": int(sum(v >= 0.3 for v in c["ho_maxiou"])),
            "ho_in50": int((cont >= 0.5).sum()), "ho_in90": int((cont >= 0.9).sum()), "ho_cont_med": med(cont),
            "oo_n": len(c["oo_maxiou"]), "oo_zero": int(sum(v == 0 for v in c["oo_maxiou"])),
            "oo_iou>=0.3": int(sum(v >= 0.3 for v in c["oo_maxiou"])),
            "n_off": len(c["K"]), "group": int(sum(k >= 2 for k in c["K"])), "K_hist": np.bincount(c["K"]).tolist() if c["K"] else [],
            "wh_hbat": mwh(c["wh_hbat"]), "wh_off": mwh(c["wh_off"]),
            "n_single": len(c["wh_off_single"]), "wh_single": mwh(c["wh_off_single"]),
            "n_group": len(c["wh_off_group"]), "wh_group": mwh(c["wh_off_group"]),
            "n_pair": len(ar), "wr_med": med(c["pair_wr"]), "wider": float(np.mean(np.array(c["pair_wr"]) > 1)) if len(ar) else float("nan"),
            "hr_med": med(c["pair_hr"]), "ar_med": med(ar), "n_pair_single": int(single.sum()),
            "ar_single_med": med(ar[single]), "pair_iou_med": med(c["ious"])}


# ----------------------------------------------------------------------------- 输出
EPS = 0.0005      # CI 一端 |界| < EPS：三位小数下印成 ±0.000，算"勉强"显著


def weak(p):
    lo, hi = p["ci95"]
    return 0 < lo < EPS or -EPS < hi < 0


def cell(p):
    """同 eval_v2.cell；只在 CI 一端四舍五入会变成 ±0.000 时把这一端印成 4 位小数。"""
    b = lambda x: f"{x:+.4f}" if 0 < abs(x) < EPS else f"{x:+.3f}"  # noqa: E731
    return f"{p['delta_mean']:+.3f} [{b(p['ci95'][0])}, {b(p['ci95'][1])}]，{p['wins']}/{p['losses']}"


def mark(p):
    d, (lo, hi) = p["delta_mean"], p["ci95"]
    t = "†" if weak(p) else ""
    return f"**{d:+.3f}**{t}" if lo > 0 else f"*{d:+.3f}*{t}" if hi < 0 else f"{d:+.3f}"


def fx(p):
    d, (lo, hi) = p["delta_mean"], p["ci95"]
    if lo > 0:
        return f"{d:+.3f}（CI 下界 ≈ 0）" if lo < EPS else f"{d:+.3f}"
    if hi < 0:
        return f"{d:+.3f}（CI < 0，上界 ≈ 0）" if hi > -EPS else f"{d:+.3f}（CI < 0）"
    return f"{d:+.3f}（CI 含 0）"


def key_points(PRS, R, GC):
    """要点：句子里的数和"是否显著"都由结果算出。"""
    q = lambda si, a, b, g, t, m="F1": PRS[si][(a, b, g, t, m)]  # noqa: E731
    tri = lambda si, a, b, g="official", m="F1": " / ".join(fx(q(si, a, b, g, t, m)) for t in IOUS)  # noqa: E731
    has = lambda si, a, b: (a, b, "hbat", 0.5, "F1") in PRS[si]  # noqa: E731
    pos = lambda si, a, b, gs=GTS, ts=IOUS: all(q(si, a, b, g, t)["ci95"][0] > 0 for g in gs for t in ts)  # noqa: E731
    nweak = lambda si, a, b, gs=GTS, ts=IOUS: sum(weak(q(si, a, b, g, t)) for g in gs for t in ts)  # noqa: E731
    sz = lambda si, k: tuple(np.mean([R[si][k][s]["size"][x] for s in SETTINGS[si][4]]) for x in ("w", "h"))  # noqa: E731
    hb = lambda si, a, b, g: fx(q(si, a, b, g, 0.5))  # noqa: E731
    xy = lambda v: f"{v[0]:.1f}×{v[1]:.1f}"  # noqa: E731
    K = ["## 要点", ""]
    if 0 in PRS and PRS[0]:
        g2 = GC["数据集 2"]; s2 = gsum(g2)
        have = [(a, b) for a, b, _ in PAIRS if has(0, a, b)]
        main4 = [("off_band_fitbox", "ba_pbtr_band_fitbox"), ("off_boxmask_bandbox_nms", "off_band_fitbox"),
                 ("off_band", "off_band_fitbox"), ("ba_pbtr_band", "ba_pbtr_band_fitbox")]
        grow = all(q(0, a, b, "official", 0.5)["delta_mean"] > q(0, a, b, "hbat", 0.5)["delta_mean"] for a, b in main4)
        allpos = [(a, b) for a, b in have if pos(0, a, b)]
        nw_ = sum(nweak(0, a, b) for a, b in allpos)
        K.append(f"- 数据集 2：{len(allpos)}/{len(have)} 个比较在全部 9 种 (GT, IoU) 下 CI > 0"
                 + (f"（其中 {nw_} 格 CI 下界 ≈ 0）" if nw_ else "") + "。"
                 f"换成官方框后差距{'变大，没有消失' if grow else '没有一致变小'}（HBAT 0.5 → 官方 0.5）："
                 f"版本 A − 论文主方法 {hb(0, *main4[0], 'hbat')} → {hb(0, *main4[0], 'official')}；"
                 f"论文主方法 − 原 concat box-mask + Voronoi {hb(0, *main4[1], 'hbat')} → {hb(0, *main4[1], 'official')}；"
                 f"fit 的增益，原 concat {hb(0, *main4[2], 'hbat')} → {hb(0, *main4[2], 'official')}，读图器 {hb(0, *main4[3], 'hbat')} → {hb(0, *main4[3], 'official')}。")
        if s2["ho_zero"] == 0 and s2["ho_in50"] == s2["ho_n"]:
            why = (f"{s2['ho_n']} 个没配上官方框的 HBAT 框全部与官方框重叠，且都有 ≥ 50% 面积落在某个官方框里（中位 {s2['ho_cont_med']:.0%}）；"
                   f"{s2['group']}/{s2['n_off']} 个官方框各框住 ≥ 2 条 HBAT 双曲线。即官方有时把一簇双曲线标成一个目标（成组框），HBAT 逐条标；"
                   "这些不是官方漏标的目标。")
        else:
            why = (f"{s2['ho_n']} 个没配上官方框的 HBAT 框里，{s2['ho_zero']} 个与任何官方框都不重叠，{s2['ho_in50']} 个有 ≥ 50% 面积落在某个官方框里；"
                   f"{s2['group']}/{s2['n_off']} 个官方框各框住 ≥ 2 条 HBAT 双曲线。")
        same = all(pos(0, a, b, ("official_ign",)) == pos(0, a, b, ("official",)) for a, b in have)
        K.append(f"- 数据集 2 两套框的目标划分不同：HBAT {g2['hbat']}、官方 {g2['off']}。" + why
                 + "官方框下，一个成组框里的逐条检出最多一个能配上，其余算 FP。"
                 f"把这些多出来的逐条框设成忽略区域（官方+忽略，控制的是框的粒度）后，版本 A − 论文主方法在 IoU 0.5 为 {hb(0, *main4[0], 'official_ign')}"
                 f"（不忽略 {hb(0, *main4[0], 'official')}）" + ("，各比较的显著性不变。" if same else "；有比较的显著性随之改变，见总览。"))
        hw, hh = s2["wh_hbat"]; ow, oh = s2["wh_off"]
        aw, ah = sz(0, "ba_pbtr_band_fitbox"); nw, nh = sz(0, "ba_pbtr_band")
        grp = s2["n_group"] > 0 and s2["wh_group"][0] * s2["wh_group"][1] > s2["wh_single"][0] * s2["wh_single"][1]
        why = ((f"一部分因为成组框（{s2['n_group']} 个，中位 {xy(s2['wh_group'])}）；只框住 ≤ 1 条的官方框（{s2['n_single']} 个）中位 {xy(s2['wh_single'])}，"
                f"与配对 HBAT 框的面积比中位数 {s2['ar_single_med']:.3f}" + ("，单个目标的官方框也偏大。" if s2["ar_single_med"] > 1 else "。")) if grp else "")
        if ow * oh > hw * hh and aw * ah > nw * nh:
            K.append(f"- 数据集 2 还有框大小的因素：官方框比 HBAT 框大（中位宽×高 {ow:.1f}×{oh:.1f} 对 {hw:.1f}×{hh:.1f}），" + why
                     + f"fit 会把框放大（版本 A {aw:.1f}×{ah:.1f}，同一网络不加 fit {nw:.1f}×{nh:.1f}）。官方框下 fit 的增益变大，可能有一部分只是框更大，"
                     "不能当作 fit 更准的证据；能说的是换成官方框后优势不消失。")
        else:
            K.append(f"- 数据集 2 框的大小：官方 {ow:.1f}×{oh:.1f}，HBAT {hw:.1f}×{hh:.1f}；" + why
                     + f"版本 A {aw:.1f}×{ah:.1f}，同一网络不加 fit {nw:.1f}×{nh:.1f}。")
    if 1 in PRS and PRS[1]:
        g1 = GC["数据集 1 新标注 pipe"]; s1 = gsum(g1)
        cf = []
        for tp, npred, ngt in (g1["ceil"][("official", t)] for t in IOUS):
            pp, rr = tp / max(npred, 1), tp / max(ngt, 1)
            cf.append(f"{2 * pp * rr / max(pp + rr, 1e-9):.3f}")
        mixed = 0.35 <= s1["wider"] <= 0.65
        K.append(f"- 数据集 1 新标注 pipe：官方框（roboflow OBB 的外接框）与 HBAT 框形状差别大，配对 IoU 中位数 {s1['pair_iou_med']:.3f}；"
                 f"配对后官方 / HBAT 宽度比中位数 {s1['wr_med']:.3f}，官方框更宽的占 {s1['wider']:.0%}"
                 + ("，不是一致地更窄或更宽，差别在位置和形状" if mixed else "") + "。"
                 f"把 HBAT 框直接当预测，官方框下 IoU 0.3 / 0.5 / 0.7 的 F1 上限只有 {' / '.join(cf)}。"
                 f"两套框的目标基本是同一批（没配上的 HBAT 框 {s1['ho_n']} 个、官方框 {s1['oo_n']} 个；框住 ≥ 2 条的官方框 {s1['group']} 个）。")
        sup = [("ba_pbtr_unsup_fitbox", "读图器不监督 + fit"), ("ba_pbtr_boxmask_fitbox", "读图器 box-mask + fit"),
               ("ba_pbtr_boxmask_bandbox_nms", "读图器 box-mask + Voronoi")]
        ok = all(pos(1, a, "ba_pbtr_band_fitbox", ("official", "official_ign")) for a, _ in sup)
        nw_ = sum(nweak(1, a, "ba_pbtr_band_fitbox", ("official", "official_ign")) for a, _ in sup)
        K.append("- 数据集 1，比监督（官方框，IoU 0.3 / 0.5 / 0.7）：" + "；".join(f"版本 A − {nm} {tri(1, a, 'ba_pbtr_band_fitbox')}" for a, nm in sup)
                 + (("。官方框、官方+忽略下全部 CI > 0" + (f"（其中 {nw_} 格 CI 下界 ≈ 0）" if nw_ else "")
                     + "：band 胜过 box-mask / 不监督不是 HBAT 框几何造成的。") if ok else "。"))
        a, b = "off_boxmask_bandbox_nms", "off_band_fitbox"
        apos = any(q(1, a, b, "official", t, "AP")["ci95"][0] > 0 for t in IOUS)
        K.append(f"- 数据集 1，论文主方法 − 原 concat box-mask + Voronoi（官方框，IoU 0.3 / 0.5 / 0.7）：ΔF1 {tri(1, a, b)}；"
                 f"ΔAP {tri(1, a, b, m='AP')}" + ("。" if apos else "，AP 上分不出差别。")
                 + f"HBAT 框下 ΔF1 {tri(1, a, b, 'hbat')}。")
        fit4 = [("ba_pbtr_band", "ba_pbtr_band_fitbox"), ("off_band", "off_band_fitbox"), ("off_band_fitbox", "ba_pbtr_band_fitbox"),
                ("off_none", "off_band_fitbox")]
        strict_gone = not pos(1, "ba_pbtr_band", "ba_pbtr_band_fitbox", ("official",), (0.5, 0.7))
        loose_ok = all(pos(1, a, b, ("official",), (0.3,)) for a, b in fit4[:2])
        K.append("- 数据集 1，fit 的增益（官方框，IoU 0.3 / 0.5 / 0.7）：读图器 " + tri(1, "ba_pbtr_band", "ba_pbtr_band_fitbox")
                 + "，原 concat " + tri(1, "off_band", "off_band_fitbox") + "；版本 A − 论文主方法 " + tri(1, "off_band_fitbox", "ba_pbtr_band_fitbox")
                 + "；论文主方法 − 无注意力 " + tri(1, "off_none", "off_band_fitbox")
                 + "。HBAT 框下这几项三个 IoU " + ("都 CI > 0" if all(pos(1, a, b, ("hbat",)) for a, b in fit4) else "并非都 CI > 0") + "（见总览）。"
                 + ("所以数据集 1 上 fit 在严格 IoU 下的收益只在 HBAT 框的框形定义下成立；只要求找到目标（IoU 0.3）时仍在。"
                    f"两套框定义不同（配对 IoU 中位数 {s1['pair_iou_med']:.3f}），但配对后宽度比中位数 {s1['wr_med']:.3f}，"
                    "原因不能简单归为官方框更窄。"
                    if strict_gone and loose_ok else ""))
    for si in PRS:
        bx = [(a, b, d) for a, b, d in PAIRS if "boxarc" in a and has(si, a, b)]
        for a, b, d in bx:
            n = sum(q(si, a, b, g, t)["ci95"][0] > 0 for g in GTS for t in IOUS)
            K.append(f"- {SETTINGS[si][0]}，{d}：HBAT 0.5 {hb(si, a, b, 'hbat')}，官方 0.5 {hb(si, a, b, 'official')}；9 格里 CI > 0 的 {n} 格。")
    if not any("boxarc" in a and has(si, a, b) for si in PRS for a, b, _ in PAIRS):
        K.append("- 伪 band 两组（原 concat / 读图器 + 伪 band + fit）还在训练或定框，本次缺；完成后重跑本脚本即可补上（见文末\"缺的组\"）。")
    return K + [""]


def main():
    GCOL = [(g, t) for g in GTS for t in IOUS]
    gkey = lambda g, t: f"{g}@{t}"  # noqa: E731
    # GT 预载（fork 后各进程共用）
    for ds in ("ds2", "ds1", "ds1old"):
        for f in range(5):
            gts(ds, f)
    avail, tasks, missing = {}, [], []
    for si, (title, ds, pre, cat, seeds, off_runs) in enumerate(SETTINGS):
        avail[si] = [k for k, _ in ARMS if available(ds, pre, k, seeds, off_runs)]
        missing += [f"{title}：{NAME[k]}（{pre}{k}）" for k, _ in ARMS if k not in avail[si]]
        tasks += [(si, k, s) for k in avail[si] for s in seeds]
    R = {si: {} for si in range(len(SETTINGS))}
    REF = {si: {} for si in range(len(SETTINGS))}
    n_check = 0
    with Pool(JOBS) as pool:
        for i, (si, key, seed, out, ref, nc) in enumerate(pool.imap_unordered(task, tasks, chunksize=1)):
            R[si].setdefault(key, {})[seed] = out
            REF[si].setdefault(key, {})[seed] = ref
            n_check += nc
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(tasks)}", flush=True)

    # ---------- 自检
    max_diff, n_same = 0.0, 0
    for si in R:
        for k in R[si]:
            for s, out in R[si][k].items():
                m, ref = out[gkey("hbat", 0.5)], REF[si][k][s]
                dd = max(abs(m["F1"] - ref["F1"]), abs(m["AP"] - ref["AP50"]))
                max_diff = max(max_diff, dd)
                n_same += int(dd == 0 and m["n_gt"] == ref["n"])
    n_runs = sum(len(R[si][k]) for si in R for k in R[si])
    sidx = {(s[1], s[3]): i for i, s in enumerate(SETTINGS)}
    known_rows, known_ok = [], True
    for ds, cat, k, val in KNOWN:
        if (ds, cat) in sidx and k in R[sidx[(ds, cat)]]:
            si = sidx[(ds, cat)]
            got = np.mean([R[si][k][s][gkey("hbat", 0.5)]["F1"] for s in SETTINGS[si][4]])
        else:                                        # 数据集 1 旧标注：只用主表函数核对
            _, _, pre, _, seeds, _ = _S[(ds, cat)]
            v2.RUNS = R16
            got = np.mean([v2.seed_metrics(ds, pre + k, s, cat)["F1"] for s in seeds])
        ok = f"{got:.3f}" == f"{val:.3f}"
        known_ok &= ok
        known_rows.append(f"| {ds}{'（' + cat + '）' if cat else ''} | {k} | {val:.3f} | {got:.3f} | {'是' if ok else '**否**'} |")
    for ds, cat, a, b, want in KNOWN_PAIRS:
        si = sidx[(ds, cat)]
        seeds = SETTINGS[si][4]
        got = v2.cell(paired([R[si][a][s][gkey("hbat", 0.5)]["F1"] for s in seeds], [R[si][b][s][gkey("hbat", 0.5)]["F1"] for s in seeds]))
        ok = got == want
        known_ok &= ok
        known_rows.append(f"| {ds}{'（' + cat + '）' if cat else ''} | {b} − {a} | {want} | {got} | {'是' if ok else '**否**'} |")

    # ---------- GT 对比
    CMP = [("数据集 2", "ds2", None), ("数据集 1 新标注 pipe", "ds1", "pipe"), ("数据集 1 旧标注（不评分）", "ds1old", None)]
    GC = {name: gt_compare(ds, cat) for name, ds, cat in CMP}
    GC_OF = {(ds, cat): name for name, ds, cat in CMP}
    for name in GC:                                  # 自检：摘要数与配对计数自洽
        c, s = GC[name], gsum(GC[name])
        assert s["ho_n"] == c["hbat_only"] and s["oo_n"] == c["off_only"] and s["n_pair"] == len(c["ious"]), name
        assert sum(s["K_hist"]) == s["n_off"] == c["off"] and s["n_single"] + s["n_group"] == s["n_off"], name
        assert s["ho_zero"] == int(sum(v == 0 for v in c["ho_cont"])), name     # 零重叠 ⇔ 包含比例为 0

    L = ["# 实验 16 补充：换成官方框、换 IoU 阈值重新评分", "",
         "问题：HBAT 框由 band 推出，fit 也沿 band 扩框。若优势只是\"GT 框和 fit 共用同一套双曲线几何\"，换成官方框、或放宽 / 收紧 IoU 后应当消失。",
         "口径：5 折合并；每个 (GT, IoU) 都在合并验证集上用同一 GT、同一 IoU 选阈值（全部类别），测试集按类别筛；AP 用同一 IoU。"
         "Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。fit / Voronoi 的定框参数仍是在 HBAT 框、IoU 0.5 的验证集上选的（没有按新 GT 重选）。",
         "GT：HBAT = gt_boxes.json（主表口径）；官方 = gt_boxes_official.json；官方+忽略 = 官方框，另把与官方框一对一配对后多出来的 HBAT 框当忽略区域"
         "（压在上面、又没配上官方框的预测不算 FP）。数据集 2 上这些多出来的框都落在官方的成组框里（官方一个框框住一簇双曲线，HBAT 逐条标），"
         "所以官方+忽略控制的是框的粒度（成组 vs 逐条），不是官方漏标（见\"两套 GT 框\"）。", ""]
    pos_kp, PRS = len(L), {}

    # 两套框的对比
    L += ["## 两套 GT 框（测试集，5 折合并）", "",
          "| 设置 | 图数 | HBAT 目标 | 官方目标 | 配上的对数 | 其中 IoU ≥ 0.3 / 0.5 / 0.7 | 配对 IoU 中位数 | HBAT 没配上 | 官方没配上 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, _, _ in CMP:
        c = GC[name]; iou = np.array(c["ious"])
        L.append(f"| {name} | {c['imgs']} | {c['hbat']} | {c['off']} | {len(iou)} | {(iou >= .3).sum()} / {(iou >= .5).sum()} / {(iou >= .7).sum()} | "
                 f"{np.median(iou):.3f} | {c['hbat_only']} | {c['off_only']} |")
    L += ["", "配对：同一张图里 HBAT 框与官方框按 IoU 从大到小贪心一对一（IoU > 0）。\"没配上\" = 一对一配对后多出来的框，不等于对方漏标，见下表。", "",
          "没配上的框落在哪里；成组框 = 框住 ≥ 2 条 HBAT 双曲线的官方框（HBAT 框 > 50% 面积在官方框内算框住）：", "",
          "| 设置 | HBAT 没配上 | 其中与官方框零重叠 / 与某官方框 IoU ≥ 0.3 | ≥ 50% / ≥ 90% 面积在某个官方框内 | 在官方框内的面积比例中位数 | "
          "官方没配上 | 其中与 HBAT 框零重叠 / IoU ≥ 0.3 | 成组框 / 官方框 | 官方框框住 0 / 1 / 2 / 3… 条 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, _, _ in CMP:
        s = gsum(GC[name])
        L.append(f"| {name} | {s['ho_n']} | {s['ho_zero']} / {s['ho_iou>=0.3']} | {s['ho_in50']} / {s['ho_in90']} | "
                 + (f"{s['ho_cont_med']:.0%}" if s["ho_n"] else "—")
                 + f" | {s['oo_n']} | {s['oo_zero']} / {s['oo_iou>=0.3']} | {s['group']} / {s['n_off']} | {' / '.join(map(str, s['K_hist']))} |")
    s = gsum(GC["数据集 2"])
    if s["ho_zero"] == 0 and s["ho_in50"] == s["ho_n"]:
        L += ["", f"数据集 2：{s['ho_n']} 个没配上的 HBAT 框全部与官方框重叠、都有 ≥ 50% 面积在某个官方框内（中位 {s['ho_cont_med']:.0%}），"
              f"{s['group']}/{s['n_off']} 个官方框是成组框。官方有时把一簇双曲线标成一个目标，HBAT 逐条标；两套框目标数的差来自这个粒度差别，不是官方漏标。"
              "官方框下，成组框里的逐条检出最多一个能配上，其余算 FP。"]
    L += ["", "配对后的框形（官方 / HBAT，同一目标比）；单条 = 框住 ≤ 1 条的官方框：", "",
          "| 设置 | 配对数 | 宽度比中位数 | 官方更宽的占比 | 高度比中位数 | 面积比中位数 | 单条官方框：配对数，面积比中位数 | "
          "官方框中位宽×高：全部 / 单条 / 成组 | HBAT 框中位宽×高 |", "|---|---|---|---|---|---|---|---|---|"]
    xy = lambda v: f"{v[0]:.1f}×{v[1]:.1f}"  # noqa: E731
    for name, _, _ in CMP:
        s = gsum(GC[name])
        L.append(f"| {name} | {s['n_pair']} | {s['wr_med']:.3f} | {s['wider']:.0%} | {s['hr_med']:.3f} | {s['ar_med']:.3f} | "
                 f"{s['n_pair_single']}，{s['ar_single_med']:.3f} | {xy(s['wh_off'])}（{s['n_off']}） / {xy(s['wh_single'])}（{s['n_single']}） / "
                 + (f"{xy(s['wh_group'])}（{s['n_group']}）" if s["n_group"] else "—") + f" | {xy(s['wh_hbat'])} |")
    L += ["", "未配对的整体中位数混了不同的目标划分（数据集 2 的成组框），比宽窄要看配对后的比值。", "",
          "天花板：把 HBAT 框本身当作分数为 1 的预测，用官方框评分（训练目标完全复现时能拿到的上限）。", "",
          "| 设置 | GT | IoU 0.3 P / R / F1 | IoU 0.5 P / R / F1 | IoU 0.7 P / R / F1 |", "|---|---|---|---|---|"]
    for name, _, _ in CMP:
        for g in ("official", "official_ign"):
            cs = []
            for t in IOUS:
                tp, npred, ngt = GC[name]["ceil"][(g, t)]
                p, r = tp / max(npred, 1), tp / max(ngt, 1)
                cs.append(f"{p:.3f} / {r:.3f} / {2 * p * r / max(p + r, 1e-9):.3f}")
            L.append(f"| {name} | {GT_SHORT[g]} | " + " | ".join(cs) + " |")
    L += ["", "HBAT 目标按截断分层（规则与其它脚本相同），以及每层里有多少配上了官方框（配对 IoU ≥ 0.5 / < 0.5）、多少没配上：", "",
          "| 设置 | 层 | 目标数 | 官方框 IoU ≥ 0.5 | 官方框 IoU < 0.5 | 没配上官方框 |", "|---|---|---|---|---|---|"]
    for name, _, _ in CMP:
        for st in STRATA:
            d = GC[name]["strata"][st]
            L.append(f"| {name} | {st} | {d['n']} | {d['iou>=0.5']} | {d['iou<0.5']} | {d['hbat_only']} |")
    c = GC["数据集 1 旧标注（不评分）"]; s = gsum(c)
    L += ["", f"数据集 1 旧标注不评分：官方 {c['off']} 个目标里有 {c['off_only']} 个没配上 HBAT 框，其中 {s['oo_zero']} 个与任何 HBAT 框都不重叠"
          "（HBAT 只标了一部分目标）。模型从没被训练去找这些目标，用官方框评分会把它们当成所有组共同的漏检；"
          "两套框的目标集合不同，不是同一个问题的另一种几何。", ""]

    # 各设置
    S_JSON = {}
    for si, (title, ds, pre, cat, seeds, off_runs) in enumerate(SETTINGS):
        Rs = R[si]
        if not Rs:
            continue
        mean = lambda k, g, t, m: np.mean([Rs[k][s][gkey(g, t)][m] for s in seeds])  # noqa: E731
        n_t = {g: Rs[next(iter(Rs))][seeds[0]][gkey(g, 0.5)]["n_gt"] for g in GTS}
        gs = gsum(GC[GC_OF[(ds, cat)]])
        L += [f"## {title}", "", f"测试目标数：HBAT {n_t['hbat']}，官方 {n_t['official']}（官方+忽略同官方）。"
              f"没配上官方框的 HBAT 框 {gs['ho_n']} 个（其中 {gs['ho_zero']} 个与官方框零重叠，{gs['ho_in50']} 个有 ≥ 50% 面积在某个官方框内）；"
              f"成组官方框（框住 ≥ 2 条 HBAT 双曲线）{gs['group']}/{gs['n_off']} 个。"
              + ("目标数的差来自官方成组框（一个框框住一簇双曲线），不是官方漏标。"
                 if gs["ho_n"] and gs["ho_zero"] == 0 and gs["ho_in50"] == gs["ho_n"] else ""), ""]
        # 总览
        hdr = " | ".join(f"{GT_SHORT[g]} {t}" for g, t in GCOL)
        L += ["### 总览：ΔF1（粗体 = CI 全 > 0，斜体 = CI 全 < 0；† = CI 靠近 0 的一端 |界| < 0.0005，只算勉强，下面配对表里这一端印 4 位小数）", "",
              f"| 比较（B − A） | {hdr} | CI > 0 / CI < 0 的格数 |", "|---|" + "---|" * len(GCOL) + "---|"]
        PR = {}
        for a, b, desc in PAIRS:
            if a not in Rs or b not in Rs:
                L.append(f"| {desc} | " + " | ".join(["（缺）"] * len(GCOL)) + " | |")
                continue
            for g, t in GCOL:
                for m in ("F1", "AP"):
                    PR[(a, b, g, t, m)] = paired([Rs[a][s][gkey(g, t)][m] for s in seeds], [Rs[b][s][gkey(g, t)][m] for s in seeds])
            ps = [PR[(a, b, g, t, "F1")] for g, t in GCOL]
            npos, nneg = sum(p["ci95"][0] > 0 for p in ps), sum(p["ci95"][1] < 0 for p in ps)
            L.append(f"| {desc} | " + " | ".join(mark(p) for p in ps) + f" | {npos} / {nneg} |")
        L.append("")
        # 各组均值
        for m, mname in (("F1", "F1"), ("AP", "AP（同一 IoU）")):
            L += [f"### 各组 {mname}", "", f"| 组 | {hdr} |", "|---|" + "---|" * len(GCOL)]
            for k, nm in ARMS:
                if k in Rs:
                    L.append(f"| {nm} | " + " | ".join(f"{mean(k, g, t, m):.3f}" for g, t in GCOL) + " |")
                else:
                    L.append(f"| {nm} | " + " | ".join(["（缺）"] * len(GCOL)) + " |")
            L.append("")
        L += ["### 各组 P / R（IoU 0.5）", "", "| 组 | HBAT P / R | 官方 P / R | 官方+忽略 P / R |", "|---|---|---|---|"]
        for k, nm in ARMS:
            if k in Rs:
                L.append(f"| {nm} | " + " | ".join(f"{mean(k, g, 0.5, 'P'):.3f} / {mean(k, g, 0.5, 'R'):.3f}" for g in GTS) + " |")
        gc = GC[GC_OF[(ds, cat)]]
        L += ["", "### 框的大小（测试集，原图像素）", "",
              "预测框：主表工作点（HBAT 框、IoU 0.5 选的阈值）上保留的框，每个 seed 取中位数再对 seed 平均。", "",
              "| 组 / GT | 中位宽 | 中位高 | 保留框数（每 seed，5 折合计） |", "|---|---|---|---|"]
        for nm, wh in (("HBAT GT", gc["wh_hbat"]), ("官方 GT", gc["wh_off"]), ("官方 GT，单条框（框住 ≤ 1 条）", gc["wh_off_single"]),
                       ("官方 GT，成组框（框住 ≥ 2 条）", gc["wh_off_group"])):
            if not wh:
                continue
            wh = np.array(wh)
            L.append(f"| {nm} | {np.median(wh[:, 0]):.1f} | {np.median(wh[:, 1]):.1f} | {len(wh)} |")
        for k, nm in ARMS:
            if k in Rs:
                sz = [Rs[k][s]["size"] for s in seeds]
                L.append(f"| {nm} | {np.mean([x['w'] for x in sz]):.1f} | {np.mean([x['h'] for x in sz]):.1f} | {np.mean([x['n'] for x in sz]):.0f} |")
        L += ["", f"GT 几行是未配对的整体中位数。同一目标配对后（{gs['n_pair']} 对）官方 / HBAT：宽度比中位数 {gs['wr_med']:.3f}"
              f"（官方更宽的占 {gs['wider']:.0%}），高度比 {gs['hr_med']:.3f}，面积比 {gs['ar_med']:.3f}；单条官方框与配对 HBAT 框的面积比 {gs['ar_single_med']:.3f}"
              f"（{gs['n_pair_single']} 对）。", ""]
        for m, mname in (("F1", "ΔF1"), ("AP", "ΔAP")):
            L += [f"### 配对 {mname} [95% CI]，胜/负", "", "| 比较（B − A） | GT | IoU 0.3 | IoU 0.5 | IoU 0.7 |", "|---|---|---|---|---|"]
            for a, b, desc in PAIRS:
                if a not in Rs or b not in Rs:
                    continue
                for g in GTS:
                    L.append(f"| {desc} | {GT_SHORT[g]} | " + " | ".join(cell(PR[(a, b, g, t, m)]) for t in IOUS) + " |")
            L.append("")
        PRS[si] = PR
        S_JSON[title] = {"ds": ds, "category": cat, "seeds": seeds,
                         "per_seed": {k: {str(s): Rs[k][s] for s in seeds} for k in Rs},
                         "paired": {f"{b} - {a} | {g}@{t} | {m}": {kk: PR[(a, b, g, t, m)][kk] for kk in ("delta_mean", "ci95", "wins", "losses")}
                                    for (a, b, g, t, m) in PR}}

    # 自检
    L += ["## 自检", "",
          f"- evaluate.collect 本身带 IoU 参数，HBAT / 官方两种 GT 直接用它；只有\"官方+忽略\"用自写的匹配。"
          f"自写匹配在不给忽略框时与 evaluate.collect 逐个预测相同（分数、TP 标记、GT 数），共比对 {n_check} 次（每组每 seed 每折、验证 / 测试、HBAT / 官方、三个 IoU），全部一致。",
          f"- HBAT 框、IoU 0.5 的结果与主表函数 eval_v2.seed_metrics 逐 seed 比对：{n_same}/{n_runs} 个 (组, seed) 的 F1、AP50、目标数完全相同（最大差 {max_diff:.1e}）。",
          f"- 已知数（ablation.md / exp12 v2.md）：{'全部复现' if known_ok else '有不一致，见下表'}。已知配对用 eval_v2.cell 原格式比对"
          "（本文件的配对表只在 CI 一端 |界| < 0.0005 时把这一端印成 4 位小数，其余与 eval_v2.cell 相同）。",
          "- 两套 GT 框的摘要数自洽（断言）：没配上的框数、配对数、成组框 + 单条框 = 官方框数；零重叠与包含比例为 0 一致。", "",
          "| 设置 | 组 / 配对 | 已知 | 本脚本 | 一致 |", "|---|---|---|---|---|"] + known_rows + [""]
    if missing:
        L += ["缺的组（训练或定框还没完成，本次跳过；完成后重跑即可补上）：", ""] + [f"- {x}" for x in missing] + [""]
    L[pos_kp:pos_kp] = key_points(PRS, R, GC)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "off16.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {"settings": S_JSON, "missing": missing, "known_ok": bool(known_ok),
          "gt_compare": {name: {k: v for k, v in GC[name].items() if not isinstance(v, list) and k != "ceil"} | {
              "ceil": {f"{g}@{t}": v for (g, t), v in GC[name]["ceil"].items()},
              "pair_iou_median": float(np.median(GC[name]["ious"])), "summary": gsum(GC[name])} for name in GC}}
    (HERE / "results" / "off16.json").write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
