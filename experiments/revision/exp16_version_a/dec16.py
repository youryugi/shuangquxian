"""实验 16 补充：解码方式公平比较 + 伪 band（boxarc）表 + 按截断分层的逐目标召回（在 v2 工作副本里运行）。

    python dec16.py            # → results/dec16.md, results/dec16.json

（1）每个设置 × 8 组（原 concat：无注意力 / box-mask / band / 伪 band；读图器：不监督 / box-mask / 伪 band / band）
     × 3 种解码（网络输出 / fit = _fitbox / Voronoi = _bandbox_nms）：测试 F1、AP50、合并验证集 F1（每 seed 在选中阈值处的
     val F1，再对 seed 平均）。每组的"验证选中的解码" = 平均 val F1 最高的那个（不看测试集）。
（2）配对比较：版本 A（读图器 band + fit）对各组（各自验证选中的解码）；论文主方法同样；band 对伪 band（同一解码）；
     伪 band + fit 对 box-mask + fit / 不监督 + fit。
（3）测试目标的逐目标召回，按截断分层（full / truncated / single_wing / no_band），每个 run 用 seed_metrics 同一个阈值。
     逐目标匹配逐图复刻 shared/evaluate.py 的 match_image（先裁到图内、按分数贪心、IoU 0.5），并逐图核对与原函数输出相同、
     逐目标 TP 之和等于 prf_at 的 TP。
     召回差除了按 seed 配对的 CI（项目惯例），另报目标级 CI：每个目标先对 seed 求平均命中，层内对目标有放回重抽（"目标"），
     以及 seed 与目标各自有放回重抽（"双向"）。另报两种不依赖各自阈值的召回：被任何分数的预测匹配上（"任意分数"），
     以及每个 run 在测试集整体精度 ≥ P_COMMON 的最低阈值处的召回（只作诊断）。
seed、run 来源、评估口径与 abl16.py 相同（从它导入）。伪 band 各组还在训练：不全的组标"（缺）"，补齐后原样重跑即可。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(HERE))
import abl16  # noqa: E402  （顺带把 exp12_split_v2 / exp1_basic / shared 加进 sys.path）

sys.path.insert(0, str(REV.parents[1] / "tools" / "annotation"))
import hbat  # noqa: E402

v2, ev, paired = abl16.v2, abl16.ev, abl16.paired
R16 = abl16.R16
SETTINGS = abl16.SETTINGS            # (标题, 数据集, 前缀, 类别, seeds, 原 concat 各组所在 runs)
JOBS = 5                              # 两台机器在训练：CPU 进程数 ≤ 6
NFOLD = 5
VA = "ba_pbtr_band_fitbox"            # 版本 A
PM = "off_band_fitbox"                # 论文主方法
# (key, 融合, 监督)
ARMS = [("off_none", "—", "无注意力"), ("off_boxmask", "原 concat", "box-mask"), ("off_band", "原 concat", "band（论文原方法）"),
        ("ba_orig_boxarc", "原 concat", "伪 band（框反推）"), ("ba_pbtr_unsup", "读图器", "不监督"),
        ("ba_pbtr_boxmask", "读图器", "box-mask"), ("ba_pbtr_boxarc", "读图器", "伪 band（框反推）"),
        ("ba_pbtr_band", "读图器", "band（版本 A 网络）")]
ARM_NAME = {k: (f"{fu} {sup}" if fu != "—" else sup) for k, fu, sup in ARMS}
DECS = [("", "网络"), ("_fitbox", "fit"), ("_bandbox_nms", "Voronoi")]
DEC_NAME = dict(DECS)
STRATA = ("full", "truncated", "single_wing", "no_band")
SMALL_N = 30                          # 层内目标少于这个数：不能单独下结论
P_COMMON = 0.5                        # 不依赖各自阈值的召回：整体精度 ≥ 这个值的最低阈值
NBOOT = 10000                         # 目标级 / 双向 bootstrap 次数（与 aggregate_cv.paired 相同）
# abl16 / ablation.md 里已有的数（测试 F1 均值，三位小数），本脚本必须逐位复现
KNOWN = {"ds2": {"off_band_fitbox": "0.568", "ba_pbtr_band": "0.508", "ba_pbtr_band_fitbox": "0.607",
                 "ba_pbtr_boxmask_fitbox": "0.496", "ba_pbtr_unsup_fitbox": "0.526"},
         "ds1pipe": {"off_band_fitbox": "0.460", "ba_pbtr_band_fitbox": "0.483"},
         "ds1old": {"ba_pbtr_band_fitbox": "0.601", "ba_pbtr_boxmask_fitbox": "0.607"}}
# 分层召回表的行：(key, 说明)
REC_ROWS = [("ba_pbtr_band_fitbox", "读图器 band + fit（版本 A）"), ("ba_pbtr_boxarc_fitbox", "读图器 伪 band + fit"),
            ("ba_pbtr_boxmask_fitbox", "读图器 box-mask + fit"), ("ba_pbtr_band", "读图器 band 网络"),
            ("ba_pbtr_boxarc", "读图器 伪 band 网络"),
            ("off_band_fitbox", "原 concat band + fit（论文主方法）"), ("ba_orig_boxarc_fitbox", "原 concat 伪 band + fit"),
            ("off_boxmask_fitbox", "原 concat box-mask + fit"), ("off_band", "原 concat band 网络"),
            ("ba_orig_boxarc", "原 concat 伪 band 网络")]
REC_PAIRS = [("读图器：band + fit − 伪 band + fit", "ba_pbtr_boxarc_fitbox", "ba_pbtr_band_fitbox"),
             ("读图器：band + fit − box-mask + fit", "ba_pbtr_boxmask_fitbox", "ba_pbtr_band_fitbox"),
             ("读图器：band 网络 − 伪 band 网络", "ba_pbtr_boxarc", "ba_pbtr_band"),
             ("原 concat：band + fit − 伪 band + fit", "ba_orig_boxarc_fitbox", "off_band_fitbox"),
             ("原 concat：band + fit − box-mask + fit", "off_boxmask_fitbox", "off_band_fitbox"),
             ("原 concat：band 网络 − 伪 band 网络", "ba_orig_boxarc", "off_band")]


def base_for(key, off_runs):
    """与 abl16 相同：原 concat 的 off_* 各组（含其 fit / Voronoi）在 off_runs；其余（含 ba_orig_boxarc）在实验 16。"""
    return off_runs if key.startswith("off_") else R16


def applicable(arm, suf):
    return not (arm == "off_none" and suf)       # 无注意力没有图可解码


def n_runs(base, ds, exp, seeds):
    ok = 0
    for s in seeds:
        for f in range(NFOLD):
            rd = base / ds / exp / f"f{f}_seed{s}"
            ok += (rd / "preds_test.json").exists() and (rd / "preds_val.json").exists()
    return ok


# ───────────────────────── 逐目标匹配 ─────────────────────────
def match_gt(preds, gts, iou_thr=ev.IOU_THR):
    """evaluate.match_image 的逐行复刻，另外返回每个 GT 被哪个分数的预测匹配（None = 没匹配）。"""
    order = sorted(preds, key=lambda p: -p[4])
    matched = [False] * len(gts)
    ms = [None] * len(gts)
    out = []
    for p in order:
        bi, bj = 0.0, -1
        for j, g in enumerate(gts):
            if matched[j]:
                continue
            iou = ev.box_iou(p, g)
            if iou > bi:
                bi, bj = iou, j
        if bj >= 0 and bi >= iou_thr:
            matched[bj] = True
            ms[bj] = p[4]
            out.append((p[4], True))
        else:
            out.append((p[4], False))
    return out, ms


def run_seed(job):
    """一个 (base, ds, exp, seed)：合并验证集选阈值（全部类别），测试集逐图匹配结果（不筛类别，汇总时再筛）。"""
    base, ds, exp, seed = job
    try:
        sv, tv, nv, test, n_img = [], [], 0, [], 0
        vc = defaultdict(lambda: [[], [], 0])        # 类别 → 只看该类验证目标（另报用）
        for f in range(NFOLD):
            rd = base / ds / exp / f"f{f}_seed{seed}"
            g = v2.gt(ds, f)
            pv = json.load(open(rd / "preds_val.json"))
            a, b, n = ev.collect(pv, g["val"])
            sv.append(a); tv.append(b); nv += n
            for c in {r.get("category") for r in g["val"].values()} - {None}:
                a, b, n = ev.collect(pv, {k: r for k, r in g["val"].items() if r.get("category") == c})
                vc[c][0].append(a); vc[c][1].append(b); vc[c][2] += n
            pt = json.load(open(rd / "preds_test.json"))
            per = {}
            for stem, item in g["test"].items():
                preds = pt.get(stem, [])
                w, h = item.get("width"), item.get("height")
                if w and h:
                    preds = [ev.clip_box(p, float(w), float(h)) for p in preds]
                m, ms = match_gt(preds, item["boxes"])
                ref, _ = ev.match_image(preds, item["boxes"])
                if m != ref:
                    raise AssertionError(f"match differs from evaluate.match_image: {exp} f{f} seed{seed} {stem}")
                per[stem] = (np.asarray([x for x, _ in m], dtype=float), np.asarray([t for _, t in m], dtype=bool), ms)
                n_img += 1
            test.append(per)
        conf, vf1 = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
        vf1c = {c: ev.prf_at(np.concatenate(x[0]), np.concatenate(x[1]), x[2], conf)["F1"] for c, x in vc.items()}
        return job, {"conf": conf, "valF1": vf1, "valF1_cat": vf1c, "test": test, "n_img": n_img}
    except (OSError, ValueError) as e:      # 正在写的 run（JSON 不完整）等：当作缺
        return job, {"error": repr(e)}


# ───────────────────────── 截断分层 ─────────────────────────
_ANN = {}


def strata(ds, f):
    """测试集每个 GT 框的层：{stem: [层, ...]}，另返回每图"有 band 参数、却没配上任何 GT 框"的标注目标数（应为 0）。"""
    man = json.load(open(v2.DATA / f"{ds}_f{f}_s100_hbatbox" / "manifest.json", encoding="utf-8"))
    p = man["hbat_json"]
    if p not in _ANN:
        _ANN[p] = json.load(open(p, encoding="utf-8"))
    ann = _ANN[p]
    out, n_unmatched = {}, {}
    for stem, item in v2.gt(ds, f)["test"].items():
        W, H = float(item["width"]), float(item["height"])
        boxes = item["boxes"]
        key = item.get("band_key")
        objs = [o for o in (ann.get(key, []) if key else []) if hbat.has_band(hbat.normalize_obj(o))]
        lab, used, miss = ["no_band"] * len(boxes), set(), 0
        for o in objs:                       # 与 exp6_band_read/train_read.band_of_boxes 相同，图尺寸用真实的 (W, H)
            hb = hbat.hyperbola_to_bbox(o, (W, H))
            if hb is None:
                miss += 1
                continue
            hbox = [hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"]]
            best, bj = 0.0, -1
            for j, b in enumerate(boxes):
                if j not in used:
                    v = ev.box_iou(hbox, b)
                    if v > best:
                        best, bj = v, j
            if best > 0.9:
                used.add(bj)
                c = hbat.cap_span_to_bottom(hbat.normalize_obj(o), (W, H))
                xv, half = c["x_vertex"], c["span"] / 2.0
                if xv <= 0 or xv >= W:
                    lab[bj] = "single_wing"
                elif xv - half < 0 or xv + half > W:
                    lab[bj] = "truncated"
                else:
                    lab[bj] = "full"
            else:
                miss += 1
        out[stem] = lab
        n_unmatched[stem] = miss
    return out, n_unmatched


# ───────────────────────── 汇总 ─────────────────────────
def iter_targets(ds, cat):
    """测试图的固定顺序（与 abl16.seed_metrics / collect 的拼接顺序相同）：(折, 图名, 图)。"""
    for f in range(NFOLD):
        for stem, item in v2.gt(ds, f)["test"].items():
            if cat is not None and item.get("category") != cat:
                continue
            yield f, stem, item


def thr_at_precision(st, tt, p0):
    """整体精度 ≥ p0 的最低分数阈值（召回最大的那个；只在同分组末尾切）；任何阈值都达不到 → inf。"""
    if len(st) == 0:
        return float("inf")
    order = np.argsort(-st, kind="stable")
    s, t = st[order], tt[order].astype(float)
    ctp, k = np.cumsum(t), np.arange(1, len(s) + 1)
    end = np.r_[s[1:] != s[:-1], True]
    ok = np.where(end & (ctp >= p0 * k - 1e-9))[0]
    return float(s[ok[-1]]) if len(ok) else float("inf")


def summarize(res, ds, cat, ST):
    """一个 seed：与 abl16.seed_metrics 相同的 F1 / P / R / AP50（同样的拼接顺序），另加 val F1、逐目标匹配分数与各层召回。"""
    conf = res["conf"]
    st, tt, nt, msl, lab = [], [], 0, [], []
    for f, stem, item in iter_targets(ds, cat):
        sc, tp, ms = res["test"][f][stem]
        st.append(sc)
        tt.append(tp)
        nt += len(item["boxes"])
        msl += [-np.inf if x is None else float(x) for x in ms]
        lab += ST[(ds, f)][0][stem]
    st, tt = np.concatenate(st), np.concatenate(tt)
    ms, lab = np.asarray(msl, dtype=float), np.asarray(lab)
    m = ev.prf_at(st, tt, nt, conf)
    hit = ms >= conf
    assert int(hit.sum()) == m["TP"], ("per-GT TP != prf_at TP", int(hit.sum()), m["TP"])
    assert int(np.isfinite(ms).sum()) == int(tt.sum()), "per-GT any-score hits != all TP predictions"
    c0 = thr_at_precision(st, tt, P_COMMON)
    m0 = ev.prf_at(st, tt, nt, c0)
    hit0 = ms >= c0
    assert int(hit0.sum()) == m0["TP"] and (m0["TP"] == 0 or m0["P"] >= P_COMMON - 1e-9), ("P_COMMON threshold", m0)

    def by_stratum(h):
        return {x: (int(h[lab == x].sum()), int((lab == x).sum())) for x in STRATA}

    return {"F1": m["F1"], "P": m["P"], "R": m["R"], "AP50": float(ev.ap50(st, tt, nt)), "valF1": res["valF1"],
            "valF1_cat": res["valF1_cat"].get(cat, float("nan")) if cat is not None else res["valF1"], "conf": conf,
            "TP": m["TP"], "n_gt": nt, "rec": by_stratum(hit), "rec_any": by_stratum(np.isfinite(ms)),
            "rec_p0": by_stratum(hit0), "conf_p0": c0, "P_p0": m0["P"], "R_p0": m0["R"], "ms": ms, "lab": lab}


# ───────────────────────── 目标级 bootstrap ─────────────────────────
_W = {}


def _counts(n, salt):
    """NBOOT 次有放回重抽 n 个的计数矩阵（同样大小共用一套抽样，结果可复现）。"""
    if (n, salt) not in _W:
        rng = np.random.default_rng(1000 * salt + n)
        _W[(n, salt)] = rng.multinomial(n, np.full(n, 1.0 / n), size=NBOOT).astype(np.float32)
    return _W[(n, salt)]


def target_ci(D):
    """D = seed × 目标 的命中差（B − A）。返回 Δ、目标重抽 CI、seed×目标 双向重抽 CI、目标胜/负（各 seed 平均命中 B > A / B < A 的目标数）。"""
    S, T = D.shape
    d = D.mean(0)
    bt = (_counts(T, 1) @ d) / T
    bw = np.einsum("bt,bt->b", _counts(S, 2) @ D, _counts(T, 3)) / (S * T)
    q = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]  # noqa: E731
    return {"delta": float(D.mean()), "ci_target": q(bt), "ci_twoway": q(bw), "n": T,
            "t_wins": int((d > 1e-12).sum()), "t_losses": int((d < -1e-12).sum())}


def f3(x):
    return f"{x:.3f}"


def main():
    # 每个设置要用的 key 与 run 位置
    plan = []                                  # (设置下标, key, base)
    for i, (_, ds, pre, cat, seeds, off_runs) in enumerate(SETTINGS):
        for arm, _, _ in ARMS:
            for suf, _ in DECS:
                if applicable(arm, suf):
                    plan.append((i, arm + suf, base_for(arm + suf, off_runs)))
    avail, jobs = {}, set()
    for i, key, base in plan:
        _, ds, pre, cat, seeds, _ = SETTINGS[i]
        k = n_runs(base, ds, pre + key, seeds)
        avail[(i, key)] = (k, NFOLD * len(seeds))
        if k == NFOLD * len(seeds):
            jobs |= {(base, ds, pre + key, s) for s in seeds}
    jobs = sorted(jobs, key=lambda j: (str(j[0]), j[1], j[2], j[3]))
    print(f"{len(jobs)} seed jobs, {JOBS} processes", flush=True)
    RES = {}
    with Pool(JOBS) as pool:
        for n, (job, r) in enumerate(pool.imap_unordered(run_seed, jobs, chunksize=2), 1):
            RES[job] = r
            if n % 50 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    bad = {j: r["error"] for j, r in RES.items() if "error" in r}
    n_img_checked = sum(r.get("n_img", 0) for r in RES.values())

    ST = {(ds, f): strata(ds, f) for ds in {s[1] for s in SETTINGS} for f in range(NFOLD)}

    # M[i][key][seed] = summarize(...)
    M, n_tp_checks, readfail = {}, 0, {}
    for i, key, base in plan:
        _, ds, pre, cat, seeds, _ = SETTINGS[i]
        rs = [RES.get((base, ds, pre + key, s)) for s in seeds]
        nfail = sum(r is not None and "error" in r for r in rs)
        if nfail:
            readfail[(i, key)] = nfail
        if any(r is None or "error" in r for r in rs):
            continue
        M.setdefault(i, {})[key] = {s: summarize(r, ds, cat, ST) for s, r in zip(seeds, rs)}
        n_tp_checks += len(seeds)

    def miss_text(i, key):
        """缺的格子：run 文件不齐 → 已有 run 数；文件齐但有 seed 读取失败（如正在写的 JSON）→ 注明。"""
        a, n = avail.get((i, key), (0, NFOLD * len(SETTINGS[i][4])))
        if (i, key) in readfail:
            return f"（缺，读取失败 {readfail[(i, key)]}/{len(SETTINGS[i][4])} 个 seed）"
        return f"（缺，{a}/{n}）"

    # 自检 1：与 abl16.seed_metrics 逐位相同（每个设置每个 key 的第一个 seed）
    n_abl, abl_bad = 0, []
    for i, key, base in plan:
        if key not in M.get(i, {}):
            continue
        _, ds, pre, cat, seeds, _ = SETTINGS[i]
        s = seeds[0]
        ref = abl16.seed_metrics(base, ds, pre + key, s, cat)
        mine = M[i][key][s]
        n_abl += 1
        if any(ref[m] != mine[m] for m in ("F1", "P", "R", "AP50")):
            abl_bad.append((SETTINGS[i][0], key, s, ref, {m: mine[m] for m in ("F1", "P", "R", "AP50")}))

    def mean(i, key, m):
        return float(np.mean([v[m] for v in M[i][key].values()]))

    # 自检 2：ablation.md 里的数
    tag = {0: "ds1pipe", 1: "ds2", 2: "ds1old"}
    known_rows = []
    for i, t in tag.items():
        for key, want in KNOWN[t].items():
            got = f3(mean(i, key, "F1")) if key in M.get(i, {}) else "（缺）"
            known_rows.append((SETTINGS[i][0], key, want, got, got == want))

    L = ["# 实验 16 补充：解码方式公平比较、伪 band 对照、按截断分层的召回", "",
         "口径与 abl16.py / ablation.md 相同：5 折合并，合并验证集（全部类别）选阈值，IoU 0.5；AP50 与阈值无关；"
         "Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。seed：数据集 1 新标注 0–9（原 concat 的 off_* 来自实验 12），"
         "数据集 2 / 数据集 1 旧标注 10–19。",
         "val F1 = 每个 seed 在合并验证集选中阈值处的 F1，再对 seed 平均；**粗体** = 该组验证选中的解码（val F1 最高，不看测试集）。"
         "注意 fit / Voronoi 的参数本身也是在同一个合并验证集上从网格里选的，它们的 val F1 比网络输出多一层选择，偏乐观。",
         "伪 band = 由框反推的弧（masks_boxarc）当注意力监督；\"（缺）\"= 该组的 run 还没齐（括号里是已有 run 数，"
         "或读取失败的 seed 数）。", "",
         "## 自检", ""]
    ok_known = all(r[4] for r in known_rows)
    n_p0_inf = sum(np.isinf(v["conf_p0"]) for d in M.values() for k in d.values() for v in k.values())
    L += [f"- ablation.md 的已知数：{'全部逐位复现' if ok_known else '有不一致'}（{sum(r[4] for r in known_rows)}/{len(known_rows)}）。",
          "", "| 设置 | key | ablation.md | 本脚本 | 相同 |", "|---|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} | {'是' if e else '否'} |" for a, b, c, d, e in known_rows]
    L += ["", f"- 与 abl16.seed_metrics 逐位比较（每设置每组第一个 seed 的 F1 / P / R / AP50）：{n_abl - len(abl_bad)}/{n_abl} 相同。",
          f"- 逐目标匹配与 evaluate.match_image 逐图输出相同：{n_img_checked} 张测试图（run × 图）全部通过；"
          f"逐目标 TP 之和 = prf_at 的 TP：{n_tp_checks} 个 (设置, 组, seed) 全部通过。",
          f"- 不依赖阈值的召回：每个 run 的\"任意分数\"命中之和 = 全部 TP 预测数，P≥{P_COMMON} 阈值处命中之和 = prf_at 的 TP 且整体 P ≥ {P_COMMON}："
          f"{n_tp_checks} 个全部通过；P≥{P_COMMON} 达不到的 run：{n_p0_inf} 个。",
          f"- 读取失败的 run（当作缺）：{len(bad)}。", ""]
    chk_at = len(L) - 1           # 目标级 CI 的核对数在各设置算完后插到这里
    for x in abl_bad:
        L.append(f"  - 不一致：{x}")
    for j, e in list(bad.items())[:10]:
        L.append(f"  - 读取失败：{j[1]}/{j[2]} seed {j[3]}：{e}")

    out_json = {"settings": {}}
    n_point_checks = [0]
    for i, (title, ds, pre, cat, seeds, off_runs) in enumerate(SETTINGS):
        R = M.get(i, {})
        if not R:
            continue
        have = lambda k: k in R  # noqa: E731

        def select(arm, metric):
            """平均 metric 最高的解码；该组全部适用的解码都齐了才定，否则 None。"""
            decs = [suf for suf, _ in DECS if applicable(arm, suf)]
            if not all(have(arm + suf) for suf in decs):
                return None
            return arm + max(decs, key=lambda suf: mean(i, arm + suf, metric))

        # （1）各组 × 解码
        sel = {arm: select(arm, "valF1") for arm, _, _ in ARMS}
        sel = {a: k for a, k in sel.items() if k}
        L += [f"## {title}", "", "### 1. 各组 × 解码（测试 F1 / 测试 AP50 / val F1）", "",
              "| 融合 | 监督 | 网络 F1 | 网络 AP50 | 网络 val F1 | fit F1 | fit AP50 | fit val F1 | Voronoi F1 | Voronoi AP50 | Voronoi val F1 | 验证选中 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, fu, sup in ARMS:
            decs = [suf for suf, _ in DECS if applicable(arm, suf) and have(arm + suf)]
            c = [fu, sup]
            for suf, nm in DECS:
                k = arm + suf
                if not applicable(arm, suf):
                    c += ["—"] * 3
                elif not have(k):
                    c += [miss_text(i, k), "", ""]
                else:
                    f1 = f3(mean(i, k, "F1"))
                    c += [f"**{f1}**" if sel.get(arm) == k else f1, f3(mean(i, k, "AP50")), f3(mean(i, k, "valF1"))]
            c.append(DEC_NAME[sel[arm][len(arm):]] if arm in sel else ("未定（解码不全）" if decs else "（缺）"))
            L.append("| " + " | ".join(c) + " |")
        sel_c = {}
        if cat is not None:      # 另报：只看该类验证目标的 val F1（同一个阈值）来选解码
            sel_c = {arm: select(arm, "valF1_cat") for arm, _, _ in ARMS}
            sel_c = {a: k for a, k in sel_c.items() if k}
            nv_all = sum(len(r["boxes"]) for f in range(NFOLD) for r in v2.gt(ds, f)["val"].values())
            nv_cat = sum(len(r["boxes"]) for f in range(NFOLD) for r in v2.gt(ds, f)["val"].values() if r.get("category") == cat)
            L += ["", f"另报：阈值和上表的 val F1 都按全部类别的验证目标（5 折合并 {nv_all} 个，其中 {cat} {nv_cat} 个；"
                  f"数据集 1 新标注里另有 rebar，fit 在 rebar 上降分）。下表只看 {cat} 验证目标的 F1（阈值不变）来选解码。", "",
                  f"| 融合 | 监督 | 网络 val F1（{cat}） | fit val F1（{cat}） | Voronoi val F1（{cat}） | 按 {cat} 验证选中 | 与上表相同 |",
                  "|---|---|---|---|---|---|---|"]
            for arm, fu, sup in ARMS:
                c = [fu, sup]
                for suf, _ in DECS:
                    k = arm + suf
                    c.append("—" if not applicable(arm, suf) else "（缺）" if not have(k) else
                             (f"**{f3(mean(i, k, 'valF1_cat'))}**" if sel_c.get(arm) == k else f3(mean(i, k, "valF1_cat"))))
                if arm in sel_c:
                    c += [DEC_NAME[sel_c[arm][len(arm):]], "是" if sel_c[arm] == sel.get(arm) else "否"]
                else:
                    c += ["（缺）", ""]
                L.append("| " + " | ".join(c) + " |")

        # （2）配对比较
        def cmp(a, b):
            if not (have(a) and have(b)):
                return None
            return [v2.cell(paired([R[a][s][m] for s in seeds], [R[b][s][m] for s in seeds])) for m in ("F1", "AP50")]

        rows = []
        for ref, rname in ((VA, "版本 A（读图器 band + fit）"), (PM, "论文主方法（原 concat band + fit）")):
            for arm, _, _ in ARMS:
                k = sel.get(arm)
                grp = f"{rname}对各组（验证选中的解码）"
                if k is None:
                    rows.append((grp, f"{rname} − {ARM_NAME[arm]}", None))
                    continue
                d = f"{rname} − {ARM_NAME[arm]}（{DEC_NAME[k[len(arm):]]}）"
                rows.append((grp, d, "same" if k == ref else cmp(k, ref)))
            for arm, _, _ in ARMS:        # 另报：按该类验证目标选出的解码与上面不同的组
                k = sel_c.get(arm)
                if k is None or k == sel.get(arm):
                    continue
                d = f"{rname} − {ARM_NAME[arm]}（{DEC_NAME[k[len(arm):]]}）"
                rows.append((f"{rname}对各组（按 {cat} 验证选，只列与上面不同的）", d, "same" if k == ref else cmp(k, ref)))
        for fu, band, arc in (("原 concat", "off_band", "ba_orig_boxarc"), ("读图器", "ba_pbtr_band", "ba_pbtr_boxarc")):
            for suf, nm in DECS:
                rows.append(("band 对伪 band（同一解码）", f"{fu}：band − 伪 band（{nm}）", cmp(arc + suf, band + suf)))
        for d, a, b in (("读图器：伪 band + fit − box-mask + fit", "ba_pbtr_boxmask_fitbox", "ba_pbtr_boxarc_fitbox"),
                        ("读图器：伪 band + fit − 不监督 + fit", "ba_pbtr_unsup_fitbox", "ba_pbtr_boxarc_fitbox"),
                        ("原 concat：伪 band + fit − box-mask + fit", "off_boxmask_fitbox", "ba_orig_boxarc_fitbox")):
            rows.append(("伪 band + fit 对其他监督 + fit", d, cmp(a, b)))
        L += ["", "### 2. 配对比较（B − A）", "", "| 分组 | 比较 | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 |", "|---|---|---|---|"]
        for grp, d, c in rows:
            if c == "same":
                L.append(f"| {grp} | {d} | （同一组） | |")
            elif c is None:
                L.append(f"| {grp} | {d} | （缺） | |")
            else:
                L.append(f"| {grp} | {d} | {c[0]} | {c[1]} |")
        # 版本 A / 论文主方法固定用 fit；若它们自己这一组按验证会选别的解码，明说
        for ref, arm, rname in ((VA, "ba_pbtr_band", "版本 A"), (PM, "off_band", "论文主方法")):
            k = sel.get(arm)
            if k is None or k == ref:
                continue
            vals = lambda m: " / ".join(f"{DEC_NAME[suf]} {f3(mean(i, arm + suf, m))}" for suf, _ in DECS)  # noqa: E731
            sp = lambda t: (" " if t[0].isascii() else "") + t  # noqa: E731
            rn = rname + (" " if rname[-1].isascii() else "")
            s1 = (f"\n注意：按全部类别的验证集，{rn}所用的网络（{ARM_NAME[arm]}）这一组自己会选{sp(DEC_NAME[k[len(arm):]])}"
                  f"（val F1：{vals('valF1')}），不是 fit；上表的{rn}按方法定义固定用 fit，不是按验证选出来的。")
            kc = sel_c.get(arm)
            if kc is not None:
                s1 += f"只看 {cat} 验证目标时选{sp(DEC_NAME[kc[len(arm):]])}（{vals('valF1_cat')}）。"
            L.append(s1)

        # （3）按截断分层的召回
        cnt = {k: 0 for k in STRATA}
        n_unm, tids = 0, []
        for f, stem, item in iter_targets(ds, cat):
            lab_s = ST[(ds, f)][0][stem]
            for j, x in enumerate(lab_s):
                cnt[x] += 1
                tids.append([f, stem, j, x])
        for f in range(NFOLD):
            n_unm += sum(ST[(ds, f)][1].values()) if cat is None else sum(
                v for st_, v in ST[(ds, f)][1].items() if v2.gt(ds, f)["test"][st_].get("category") == cat)
        lab = np.asarray([t[3] for t in tids])
        ntot = len(lab)
        assert ntot == sum(cnt.values())
        for k in R:                          # 每个 run 的逐目标顺序与这里的目标表一致
            for s in seeds:
                assert np.array_equal(R[k][s]["lab"], lab), ("target order", k, s)
        MASK = {x: lab == x for x in STRATA}
        MASK["全部"] = np.ones(ntot, dtype=bool)
        COLS = list(STRATA) + ["全部"]
        nhead = lambda x: f"{x}（n={int(MASK[x].sum())}{'，<' + str(SMALL_N) if 0 < MASK[x].sum() < SMALL_N else ''}）"  # noqa: E731

        def hitmat(k, meas):
            """seed × 目标 的命中矩阵：own = 各 run 验证选中的阈值；any = 任意分数；p0 = 整体精度 ≥ P_COMMON 的最低阈值。"""
            rows = []
            for s in seeds:
                v = R[k][s]
                rows.append(np.isfinite(v["ms"]) if meas == "any" else v["ms"] >= v["conf" if meas == "own" else "conf_p0"])
            return np.vstack(rows).astype(float)

        L += ["", "### 3. 测试目标按截断分层的召回（各 run 在验证选中的阈值处）", "",
              f"测试目标（5 折合并）：full {cnt['full']}，truncated {cnt['truncated']}，single_wing {cnt['single_wing']}，"
              f"no_band {cnt['no_band']}，共 {ntot}；有 band 参数却没配上任何框的标注目标 {n_unm} 个。"
              "召回是在各自阈值下算的，阈值低的组召回自然偏高，所以同时列出整体 P（不依赖阈值的召回见 3d）。", "",
              "| 组 | " + " | ".join(nhead(x) for x in COLS) + " | 整体 P |",
              "|---|" + "---|" * (len(COLS) + 1)]

        def rec(k, s, x):
            tp, n = R[k][s]["rec"][x]
            return tp / n if n else float("nan")

        for k, d in REC_ROWS:
            if not have(k):
                L.append(f"| {d} | {miss_text(i, k)} |" + " |" * len(COLS))
                continue
            H = hitmat(k, "own")
            for x in STRATA:                 # 矩阵算出的层召回与逐 seed 计数一致
                if cnt[x]:
                    assert np.allclose(H[:, MASK[x]].mean(1), [rec(k, s, x) for s in seeds])
            assert np.allclose(H.mean(1), [R[k][s]["R"] for s in seeds])
            c = [f3(np.mean([rec(k, s, x) for s in seeds])) if cnt[x] else "—" for x in STRATA]
            L.append(f"| {d} | " + " | ".join(c) + f" | {f3(mean(i, k, 'R'))} | {f3(mean(i, k, 'P'))} |")

        L += ["", "#### 3b. 召回差，按 seed 配对（项目惯例）", "",
              "| 召回差（B − A） | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        for d, a, b in REC_PAIRS:
            if not (have(a) and have(b)):
                L.append(f"| {d} | （缺） |" + " |" * (len(COLS) - 1))
                continue
            c = [v2.cell(paired([rec(a, s, x) for s in seeds], [rec(b, s, x) for s in seeds])) if cnt[x] else "—" for x in STRATA]
            c.append(v2.cell(paired([R[a][s]["R"] for s in seeds], [R[b][s]["R"] for s in seeds])))
            L.append(f"| {d} | " + " | ".join(c) + " |")

        # 目标级 CI
        TCI = {}
        for d, a, b in REC_PAIRS:
            if not (have(a) and have(b)):
                continue
            for meas in ("own", "any", "p0"):
                D = hitmat(b, meas) - hitmat(a, meas)
                for x in COLS:
                    if MASK[x].sum() == 0:
                        continue
                    r = target_ci(D[:, MASK[x]])
                    if meas == "own":        # 点估计必须与按 seed 配对的 Δ 相同
                        ref = (paired([rec(a, s, x) for s in seeds], [rec(b, s, x) for s in seeds]) if x != "全部"
                               else paired([R[a][s]["R"] for s in seeds], [R[b][s]["R"] for s in seeds]))["delta_mean"]
                        assert abs(ref - r["delta"]) < 1e-9, ("target CI point estimate", d, x, ref, r["delta"])
                        n_point_checks[0] += 1
                    TCI.setdefault(d, {}).setdefault(meas, {})[x] = r

        def tcell(r, full=True):
            s_ = f"{r['delta']:+.3f}；"
            if full:
                s_ += f"目标 [{r['ci_target'][0]:+.3f}, {r['ci_target'][1]:+.3f}]；"
            return s_ + f"双向 [{r['ci_twoway'][0]:+.3f}, {r['ci_twoway'][1]:+.3f}]；目标 {r['t_wins']}/{r['t_losses']}"

        L += ["", f"按 seed 配对的 CI 只对 {len(seeds)} 个 seed 重抽，把测试目标当成固定的：目标少的层里，同一小批目标上的差别在每个 seed "
              "上重复出现，就会显得显著。下表另给目标级 CI：\"目标\" = 每个目标先对 seed 求平均命中，再在层内对目标有放回重抽；"
              f"\"双向\" = seed 和目标各自有放回重抽（{NBOOT} 次）。\"目标 a/b\" = B 的平均命中高于 / 低于 A 的目标数。"
              f"n < {SMALL_N} 的层（表头标 <{SMALL_N}）目标太少，不能单独下结论。", "",
              "#### 3c. 召回差的目标级 CI（各自阈值处）", "",
              "| 召回差（B − A） | " + " | ".join(nhead(x) for x in COLS) + " |", "|---|" + "---|" * len(COLS)]
        for d, a, b in REC_PAIRS:
            if d not in TCI:
                L.append(f"| {d} | （缺） |" + " |" * (len(COLS) - 1))
                continue
            L.append(f"| {d} | " + " | ".join(tcell(TCI[d]["own"][x]) if x in TCI[d]["own"] else "—" for x in COLS) + " |")

        # 不依赖各自阈值的召回
        L += ["", "#### 3d. 不依赖各自阈值的召回（诊断）", "",
              "两种口径：\"任意分数\" = 被任何一个预测（不论分数）匹配上的目标比例，看这组能不能找到这个目标"
              "（也取决于解码保留多少低分框）；"
              f"\"P≥{P_COMMON}\" = 每个 run 取测试集整体精度 ≥ {P_COMMON} 的最低阈值（召回最大的那个），再看各层召回。"
              f"后者的阈值用了测试集，只用来把\"能不能找到\"和\"阈值严不严\"分开，不用于选模型；任何阈值都达不到 P≥{P_COMMON} 的 run "
              f"召回按 0 计（个数见最后一列）。格子 = 任意分数 / P≥{P_COMMON}。", "",
              "| 组 | " + " | ".join(nhead(x) for x in COLS) + f" | P≥{P_COMMON} 阈值达不到的 run |",
              "|---|" + "---|" * (len(COLS) + 1)]
        for k, d in REC_ROWS:
            if not have(k):
                L.append(f"| {d} | {miss_text(i, k)} |" + " |" * len(COLS))
                continue
            Ha, H0 = hitmat(k, "any"), hitmat(k, "p0")
            c = [f"{f3(Ha[:, MASK[x]].mean())} / {f3(H0[:, MASK[x]].mean())}" if MASK[x].sum() else "—" for x in COLS]
            nun = sum(np.isinf(R[k][s]["conf_p0"]) for s in seeds)
            L.append(f"| {d} | " + " | ".join(c) + f" | {nun}/{len(seeds)} |")
        L += ["", "| 召回差（B − A） | 口径 | " + " | ".join(COLS) + " |", "|---|---|" + "---|" * len(COLS)]
        for d, a, b in REC_PAIRS:
            if d not in TCI:
                L.append(f"| {d} | | （缺） |" + " |" * (len(COLS) - 1))
                continue
            for meas, mn in (("any", "任意分数"), ("p0", f"P≥{P_COMMON}")):
                L.append(f"| {d} | {mn} | " + " | ".join(tcell(TCI[d][meas][x], full=False) if x in TCI[d][meas] else "—" for x in COLS) + " |")
        L.append("")

        out_json["settings"][title] = {
            "ds": ds, "prefix": pre, "category": cat, "seeds": seeds, "strata_counts": cnt,
            "val_selected_decoder": sel, "val_selected_decoder_by_category_val": sel_c,
            "missing": {k: miss_text(i, k) for (j, k) in avail if j == i and k not in R},
            "per_seed": {k: {str(s): {m: (({x: list(t) for x, t in v[m].items()}) if m.startswith("rec")
                                          else None if isinstance(v[m], float) and np.isinf(v[m]) else v[m])
                                      for m in ("F1", "P", "R", "AP50", "valF1", "valF1_cat", "conf", "TP", "n_gt", "rec",
                                                "rec_any", "rec_p0", "conf_p0", "P_p0", "R_p0")}
                             for s, v in R[k].items()} for k in R},
            "recall_diff_target_ci": TCI,
            "targets": tids,
            "per_target_mean_hit": {k: {meas: [round(float(x), 3) for x in hitmat(k, meas).mean(0)] for meas in ("own", "any", "p0")}
                                    for k, _ in REC_ROWS if have(k)}}
        _W.clear()

    L.insert(chk_at, f"- 目标级 CI 的点估计 = 按 seed 配对的召回差（各自阈值处）：{n_point_checks[0]} 个 (设置, 比较, 层) 全部相同。")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "dec16.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (HERE / "results" / "dec16.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n".join(L))
    if abl_bad or not ok_known:
        print("SELF-CHECK FAILED", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
