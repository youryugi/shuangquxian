"""实验 16 补充：band 只作旁路输出（不喂给检测头）+ fit，对版本 A——把图喂给检测器对整个方法是否必要（在 v2 工作副本里运行）。

    python bh16.py            # → results/bh16.md

ctxbh 的 run 没跑完也能跑、不用改：缺的标（缺），只跑完一部分 seed 的标出 seed 数，判断表标"数据不全"。
seed、run 位置、指标与 abl16.py / ctx16.py 完全相同（直接复用 abl16 的 SETTINGS / seed_metrics、aggregate_cv.paired、eval_v2.cell）：
数据集 1 新标注 seed 0–9（off_* 来自实验 12，其余来自实验 16），数据集 2 / 数据集 1 旧标注 seed 10–19（全部来自实验 16）。
F1 / P / R：5 折合并、合并验证集选阈值、IoU 0.5；AP50 与阈值无关。Δ = B − A，按 seed 配对，95% bootstrap CI，胜/负。
val F1 = 每个 seed 在合并验证集选中阈值处的 F1（全部类别），再对 seed 平均；"验证选中的解码"与 dec16.py 相同：
网络 / fit / Voronoi 三种解码都齐时取平均 val F1 最高的（同分取靠前的）。
判断规则（README.md 最后一节，开跑前定）：主 = 版本 A（ba_pbtr_band_fitbox）− 旁路版（ba_ctxbh_band_fitbox）的 ΔF1；
seed 齐且 CI 下界 > 0 → 成立（把图喂给检测器对整个方法有贡献），否则不成立；run 不齐 → 数据不全。
每个 Δ 另按 δ = 0.02 分类，按 README 开跑前定的顺序依次判断：更好（CI 下界 > 0）/ 等价（CI 在 ±δ 内）/ 不劣（下界 > −δ）/
更差（上界 < 0）/ 不确定（其他）；边界一律严格，用未舍入的 CI。CI 整体 < 0 但下界 > −δ 归等价，另标"（CI 不含 0）"。
"""
from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

import abl16 as A

v2, ev, paired, HERE, R16 = A.v2, A.ev, A.paired, A.HERE, A.R16
PRIMARY = 3  # A.SETTINGS 的前 3 个是主判断设置；第 4 个（数据集 1 新标注全部类别）另报
SET_SHORT = ["数据集 1 新标注 pipe", "数据集 2", "数据集 1 旧标注", "数据集 1 新标注全部类别"]  # 与 A.SETTINGS 同序
NFOLD = 5
DELTA = 0.02
VA, SO, PM, CTXB = "ba_pbtr_band_fitbox", "ba_ctxbh_band_fitbox", "off_band_fitbox", "ba_ctxb_none"
BH = "ba_ctxbh_"
BH_ARMS = [("band", "band"), ("boxmask", "box-mask"), ("boxarc", "伪 band")]
DECS = [("", "网络"), ("_fitbox", "fit"), ("_bandbox_nms", "Voronoi")]
DEC_NAME = dict(DECS)
ROWS = [  # (key, 说明)
    ("off_none", "无注意力（baseline）"),
    (PM, "论文主方法（原 concat + band + fit）"),
    (CTXB, "ctxb：只加上下文块，无注意力头"),
    (BH + "band", "旁路版 band（网络直接输出）"),
    (SO, "旁路版 band + fit"),
    (BH + "band_bandbox_nms", "旁路版 band + Voronoi"),
    (BH + "band__uniform", "↳ 推理时换成均匀图（应与网络逐位相同）"),
    (BH + "boxmask", "旁路版 box-mask（网络）"),
    (BH + "boxmask_fitbox", "旁路版 box-mask + fit"),
    (BH + "boxmask_bandbox_nms", "旁路版 box-mask + Voronoi"),
    (BH + "boxarc", "旁路版伪 band（网络）"),
    (BH + "boxarc_fitbox", "旁路版伪 band + fit"),
    (BH + "boxarc_bandbox_nms", "旁路版伪 band + Voronoi"),
    ("ba_pbtr_band", "读图器 + band（版本 A 网络）"),
    (VA, "版本 A（读图器 + band + fit）"),
    ("ba_pbtr_boxmask_fitbox", "读图器 + box-mask + fit"),
    ("ba_pbtr_boxarc_fitbox", "读图器 + 伪 band + fit"),
]
KEYS = [k for k, _ in ROWS]
SHORT = {"off_none": "无注意力", PM: "论文主方法（+ fit）", CTXB: "ctxb",
         BH + "band": "旁路 band（网络）", SO: "旁路 band + fit", BH + "band_bandbox_nms": "旁路 band + Voronoi",
         BH + "band__uniform": "旁路 band，均匀图",
         BH + "boxmask": "旁路 box-mask（网络）", BH + "boxmask_fitbox": "旁路 box-mask + fit",
         BH + "boxmask_bandbox_nms": "旁路 box-mask + Voronoi",
         BH + "boxarc": "旁路伪 band（网络）", BH + "boxarc_fitbox": "旁路伪 band + fit", BH + "boxarc_bandbox_nms": "旁路伪 band + Voronoi",
         "ba_pbtr_band": "版本 A 网络", VA: "版本 A（+ fit）", "ba_pbtr_boxmask_fitbox": "读图器 box-mask + fit",
         "ba_pbtr_boxarc_fitbox": "读图器伪 band + fit"}
G = lambda net, fit: ("gain", net, fit)  # noqa: E731  fit 带来的增益（逐 seed：fit − 网络）
SEL = ("sel", BH + "boxmask")              # 该组验证选中的解码（每个设置各自选）
PAIRS = [  # (主 / 另报, A, B, 说明)；Δ = B − A
    ("主", SO, VA, "把图喂给检测器（读图器）对只作旁路输出，都是 band + fit"),
    ("另报", PM, SO, "旁路版对论文主方法"),
    ("另报", BH + "boxmask_fitbox", SO, "band 特有（旁路，都加 fit）"),
    ("另报", BH + "boxarc_fitbox", SO, "手工 band 对由框推出的伪 band（旁路，都加 fit）"),
    ("另报", CTXB, SO, "整个方法对只加上下文"),
    ("另报", CTXB, BH + "band", "band 辅助损失对网络的作用（都不加 fit）"),
    ("另报", BH + "band", SO, "fit 的增益（旁路 band）"),
    ("另报", BH + "band_bandbox_nms", SO, "Voronoi → fit（旁路 band）"),
    ("另报", G(BH + "band", SO), G("ba_pbtr_band", VA), "交互：fit 的增益，版本 A 上 − 旁路版上（逐 seed 增益之差）"),
    ("另报", SEL, SO, "旁路 box-mask（验证选中的解码）→ 旁路 band + fit"),
    ("另报", BH + "band", "ba_pbtr_band", "网络对网络：喂图对旁路（都用 band 监督，都不加 fit）"),
    ("另报", BH + "boxmask_fitbox", "ba_pbtr_boxmask_fitbox", "喂图对旁路，box-mask + fit"),
    ("另报", BH + "boxarc_fitbox", "ba_pbtr_boxarc_fitbox", "喂图对旁路，伪 band + fit"),
]
GLANCE = ["off_none", CTXB, BH + "band", SO, "ba_pbtr_band", VA, PM]
# 已有结果（ablation.md / ctx16.md，测试 F1 均值三位小数），本脚本必须逐位复现；{设置下标: {key: 数}}
KNOWN = {1: {"off_none": "0.464", PM: "0.568", "ba_pbtr_band": "0.508", VA: "0.607", CTXB: "0.531"},
         0: {VA: "0.483", CTXB: "0.470"},
         2: {VA: "0.601", CTXB: "0.578"}}


def base_of(k, off_runs):
    """与 abl16 / ctx16 相同：原 concat 的 off_* 各组在 off_runs（数据集 1 新标注 = 实验 12），其余在实验 16。"""
    return off_runs if k.startswith("off_") else R16


def trained(k):
    """推理时换图 / fit / Voronoi 的 run 不另外训练，参数量取训练它的那个 run。"""
    k = k.split("__")[0]
    for suf in ("_fitbox", "_bandbox_nms"):
        if k.endswith(suf):
            return k[: -len(suf)]
    return k


_VAL = {}


def val_f1(base, ds, exp, seed):
    """合并验证集（全部类别）选中阈值处的 F1，与 dec16.run_seed 的 valF1 相同；不依赖测试类别，缓存。"""
    key = (str(base), ds, exp, seed)
    if key not in _VAL:
        sv, tv, nv = [], [], 0
        for f in range(NFOLD):
            a, b, n = ev.collect(json.load(open(base / ds / exp / f"f{f}_seed{seed}" / "preds_val.json")), v2.gt(ds, f)["val"])
            sv.append(a); tv.append(b); nv += n
        _VAL[key] = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)[1]
    return _VAL[key]


def load(ds, pre, cat, seeds, off_runs):
    """R[key] = {seed: 指标}，只收 5 折都有 preds_val / preds_test 且读得通的 seed（训练中途的 run 当缺）；
    另返回每个 key 已有的 run 数（5 折 × seed）。"""
    R, nrun = {}, {}
    for k in KEYS:
        base = base_of(k, off_runs)
        R[k], nrun[k] = {}, 0
        for s in seeds:
            rds = [base / ds / f"{pre}{k}" / f"f{f}_seed{s}" for f in range(NFOLD)]
            ok = [(rd / "preds_val.json").exists() and (rd / "preds_test.json").exists() for rd in rds]
            nrun[k] += sum(ok)
            if not all(ok):
                continue
            try:
                m = A.seed_metrics(base, ds, pre + k, s, cat)
                m["valF1"] = val_f1(base, ds, pre + k, s)
                R[k][s] = m
            except (OSError, ValueError, KeyError):
                continue
    return R, nrun


def params(ds, pre, seeds, off_runs, k, found=None):
    t = trained(k)
    vals = set()
    for s in seeds:
        for f in range(NFOLD):
            p = base_of(t, off_runs) / ds / f"{pre}{t}" / f"f{f}_seed{s}" / "run_info.json"
            try:
                v = float(json.load(open(p))["params_M"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            vals.add(round(v, 3))
            if found is not None:
                found.setdefault(t, {}).setdefault((ds, pre), {})[(s, f)] = v
    return " / ".join(f"{v:.3f}" for v in sorted(vals)) if vals else "（缺）"


def mean(R, k, m):
    return float(np.mean([R[k][s][m] for s in R[k]]))


def fmt_mean(R, k, m, seeds):
    if not R[k]:
        return "（缺）"
    return f"{mean(R, k, m):.3f}" + ("" if len(R[k]) == len(seeds) else f"（{len(R[k])}/{len(seeds)}）")


def select(R, arm, seeds):
    """与 dec16.select 相同：网络 / fit / Voronoi 都齐（seed 满）时，取平均 val F1 最高的解码；否则 None。"""
    decs = [arm + suf for suf, _ in DECS]
    if not all(len(R[k]) == len(seeds) for k in decs):
        return None
    return max(decs, key=lambda k: mean(R, k, "valF1"))


def resolve(spec, sel):
    if isinstance(spec, tuple) and spec[0] == "sel":
        return sel.get(spec[1])
    return spec


def seeds_of(R, spec):
    if isinstance(spec, tuple):
        return set(R[spec[1]]) & set(R[spec[2]])
    return set(R[spec])


def value(R, spec, s, m):
    if isinstance(spec, tuple):
        return R[spec[2]][s][m] - R[spec[1]][s][m]
    return R[spec][s][m]


def name(spec, sel=None):
    if isinstance(spec, tuple) and spec[0] == "gain":
        return f"{SHORT[spec[1]].replace('（网络）', '').replace(' 网络', '')} 的 fit 增益"
    if isinstance(spec, tuple) and spec[0] == "sel":
        k = (sel or {}).get(spec[1])
        dec = DEC_NAME[k[len(spec[1]):]] if k else "未定，解码不全"
        return f"{SHORT[spec[1]].split('（')[0]}（验证选中：{dec}）"
    return SHORT[spec]


def compare(R, a, b, seeds):
    """按 seed 配对；只用两边都有的 seed。返回 (n, {指标: paired 结果})，n < 2 或一边未定时结果为 None。"""
    if a is None or b is None:
        return 0, None
    common = [s for s in seeds if s in seeds_of(R, a) and s in seeds_of(R, b)]
    if len(common) < 2:
        return len(common), None
    return len(common), {m: paired([value(R, a, s, m) for s in common], [value(R, b, s, m) for s in common])
                         for m in ("F1", "AP50", "P", "R")}


def cls(ci, d=DELTA):
    """README 开跑前定的顺序：更好 → 等价 → 不劣 → 更差 → 不确定；边界一律严格（用未舍入的 CI）。
    这个顺序下，CI 整体 < 0 但下界 > −δ 归"等价"（不是"更差"）；"更差"只剩下界 ≤ −δ 且上界 < 0。"""
    lo, hi = ci
    if lo > 0:
        return "更好"
    if lo > -d and hi < d:
        return "等价"
    if lo > -d:
        return "不劣"
    if hi < 0:
        return "更差"
    return "不确定"


def label(ci, d=DELTA):
    """cls 加注：被归为"等价"但 CI 不含 0（只可能整体 < 0）时加"（CI 不含 0）"，保留这条信息。"""
    c = cls(ci, d)
    return c + "（CI 不含 0）" if c == "等价" and ci[1] < 0 else c


def mirror(ci):
    return [-ci[1], -ci[0]]


def verdict(R, seeds):
    """主规则：版本 A − 旁路版 band + fit 的 ΔF1。"""
    n, p = compare(R, SO, VA, seeds)
    full = len(R[SO]) == len(seeds) and len(R[VA]) == len(seeds)
    if not full:
        miss = [f"{SHORT[k]} 只有 {len(R[k])}/{len(seeds)} 个 seed" for k in (SO, VA) if len(R[k]) < len(seeds)]
        return "数据不全", "；".join(miss), n, p
    ci = p["F1"]["ci95"]
    c = cls(ci)
    if c == "更好":
        return "成立", "CI 下界 > 0：把图喂给检测器对整个方法有贡献", n, p
    if c == "等价" and ci[1] < 0:
        note = "CI 整体 < 0 但在 ±0.02 内：按开跑前定的顺序归等价（旁路版略好，差距在 ±0.02 内）；没有证据表明需要把图喂给检测器"
    else:
        note = {"等价": "两者在 ±0.02 内等价：没有证据表明需要把图喂给检测器",
                "不劣": "版本 A 不劣但不显著更好：没有证据表明需要把图喂给检测器",
                "更差": "CI 整体 < 0 且下界超出 −0.02：旁路版更好，不需要把图喂给检测器",
                "不确定": "CI 含 0 且超出 ±0.02：没有证据表明需要把图喂给检测器（也不能说等价）"}[c]
    return "不成立", note, n, p


def ident_check():
    """每个 ctxbh run：__uniform / __gt 的 preds_test.json（另报 preds_val.json）与原 run 逐字节相同。
    返回 {(数据集, 变体, 文件): Counter(相同 / 不同 / 缺 / 读取失败)}；文件不同但有一边不是完整 JSON（正在写）→ 读取失败。"""
    out = {}
    done = set()
    for _, ds, pre, _, seeds, _ in A.SETTINGS[:PRIMARY]:
        if ds in done:
            continue
        done.add(ds)
        for arm, _ in BH_ARMS:
            e = f"{pre}{BH}{arm}"
            for var in ("__uniform", "__gt"):
                for fn in ("preds_test.json", "preds_val.json"):
                    c = out.setdefault((ds, var, fn), Counter())
                    for s in seeds:
                        for f in range(NFOLD):
                            p0, p1 = (R16 / ds / x / f"f{f}_seed{s}" / fn for x in (e, e + var))
                            if not (p0.exists() and p1.exists()):
                                c["缺"] += 1
                                continue
                            b0, b1 = p0.read_bytes(), p1.read_bytes()
                            if b0 == b1:
                                c["相同"] += 1
                                continue
                            try:
                                json.loads(b0); json.loads(b1)
                                c["不同"] += 1
                            except ValueError:
                                c["读取失败"] += 1
    return out


def repro_check():
    """ctxb.py 拆成 _build_ctx / _detect 后重训的 c_ba_ctxb_none seed 10 五折（runs_check）与已有 run 逐字节相同。"""
    c = Counter()
    for f in range(NFOLD):
        p0 = R16 / "ds2" / "c_ba_ctxb_none" / f"f{f}_seed10" / "preds_test.json"
        p1 = HERE / "runs_check" / "ds2" / "c_ba_ctxb_none" / f"f{f}_seed10" / "preds_test.json"
        c["缺" if not (p0.exists() and p1.exists()) else ("相同" if p0.read_bytes() == p1.read_bytes() else "不同")] += 1
    return c


def counter_text(c):
    return "，".join(f"{k} {c[k]}" for k in ("相同", "不同", "缺", "读取失败") if c[k] or k in ("相同", "不同"))


def main():
    stamp = time.strftime("%Y-%m-%d %H:%M")
    data, found = [], {}
    for i, (title, ds, pre, cat, seeds, off_runs) in enumerate(A.SETTINGS):
        R, nrun = load(ds, pre, cat, seeds, off_runs)
        sel = {BH + arm: select(R, BH + arm, seeds) for arm, _ in BH_ARMS}
        prm = {k: params(ds, pre, seeds, off_runs, k, found) for k in KEYS}
        data.append((i, i < PRIMARY, title, ds, pre, seeds, off_runs, R, nrun, sel, prm))

    L = ["# 实验 16 补充：band 只作旁路输出（不喂给检测头）+ fit——把图喂给检测器对整个方法是否必要", "",
         f"（{stamp} 生成；ctxbh 的 run 没跑完时可重跑 `python bh16.py`，不用改）", "",
         "**问题**：版本 A 把 band 监督的注意力图喂给检测器（读图器），再用 fit 把图解码成框。ctx16.md 显示网络层面的提升来自上下文支路，"
         "不是这张图。那么对整个方法（+ fit）来说，把图喂给检测器还有没有必要？",
         "**旁路版**（ctxbh）：检测通路 = ctxb（bottleneck 上的上下文块，初始化与 ctxb 逐参数相同）；另加论文原来的注意力头"
         "（初始化与版本 A 的注意力头逐参数相同），按 band / box-mask / 伪 band 监督（BCE + Dice，0.7），输出不进检测通路，"
         "只缓存给 fit（同一套 fit15.py，合并验证集选参）。",
         "**主规则（开跑前定）**：版本 A（`ba_pbtr_band_fitbox`）− 旁路版（`ba_ctxbh_band_fitbox`）的 ΔF1，按 seed 配对；"
         "seed 齐且 95% CI 下界 > 0 → **成立**（把图喂给检测器对整个方法有贡献）；否则 **不成立**（没有证据表明需要喂图，"
         "band 的作用就是给 fit 用的旁路输出）；run 不齐 → **数据不全**。",
         f"**δ = {DELTA} 分类**（对 Δ = B − A，按 README 开跑前定的顺序依次判断）：更好（CI 下界 > 0）/ 等价（CI 在 ±{DELTA} 内）/ "
         f"不劣（下界 > −{DELTA}）/ 更差（上界 < 0）/ 不确定（其他）。边界一律严格，用未舍入的 CI 判断（表里 3 位小数正好是 ±0.020 时可能落在任一边）。"
         f"按这个顺序，CI 整体 < 0 但下界 > −{DELTA} 归等价，另标\"（CI 不含 0）\"；\"更差\"只指上界 < 0 且下界 ≤ −{DELTA}。"
         "\"反向读\" = 同一个 CI 取反（旁路版 − 版本 A）后的分类。", "",
         "## 判断（主规则，三个主设置）", "",
         "| 设置 | 旁路版 band + fit F1 | 版本 A F1 | ΔF1（版本 A − 旁路版）[95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 | δ 分类（版本 A 对旁路版） | 反向读（旁路版对版本 A） | 判断 | 说明 |",
         "|---|---|---|---|---|---|---|---|---|"]
    tally = {}
    for i, prim, title, ds, pre, seeds, off_runs, R, nrun, sel, prm in data:
        if not prim:
            continue
        v, note, n, p = verdict(R, seeds)
        tally.setdefault(v, []).append(SET_SHORT[i])
        fa = f"{fmt_mean(R, SO, 'F1', seeds)}" if R[SO] else f"（缺，{nrun[SO]}/{NFOLD * len(seeds)} 个 run）"
        fb = f"{fmt_mean(R, VA, 'F1', seeds)}" if R[VA] else f"（缺，{nrun[VA]}/{NFOLD * len(seeds)} 个 run）"
        if p is None:
            d1 = d2 = c1 = c2 = "（缺）"
        else:
            tag = "" if n == len(seeds) else f"（部分，n = {n}）"
            d1, d2 = v2.cell(p["F1"]) + tag, v2.cell(p["AP50"]) + tag
            c1, c2 = label(p["F1"]["ci95"]) + tag, label(mirror(p["F1"]["ci95"])) + tag
        L.append(f"| {title} | {fa} | {fb} | {d1} | {d2} | {c1} | {c2} | **{v}** | {note} |")
    L += ["", "结论：" + "；".join(f"{v}：{'、'.join(t)}" for v, t in tally.items()) + "。", ""]

    L += ["## F1 一览（括号里是 seed 数不满时的已有 seed 数）", "",
          "| 设置 | " + " | ".join(SHORT[k] for k in GLANCE) + " |", "|---" * (len(GLANCE) + 1) + "|"]
    for i, prim, title, ds, pre, seeds, off_runs, R, nrun, sel, prm in data:
        L.append(f"| {title} | " + " | ".join(fmt_mean(R, k, "F1", seeds) if R[k] else "（缺）" for k in GLANCE) + " |")
    L += ["", "seed 数不满时均值只在已有 seed 上算，不能和满 seed 的格子直接比；配对比较只用两边都有的 seed（n 列）。", ""]

    # ───────── 自检 ─────────
    L += ["## 自检", ""]
    rows, ok = [], []
    for i, kn in KNOWN.items():
        R, seeds = data[i][7], data[i][5]
        for k, want in kn.items():
            got = f"{mean(R, k, 'F1'):.3f}" if len(R[k]) == len(seeds) else (f"（缺，{len(R[k])}/{len(seeds)}）")
            rows.append(f"| {data[i][2]} | `{k}` | {want} | {got} | {'是' if got == want else '否'} |")
            ok.append(got == want)
    L += [f"1. 已知数（ablation.md / ctx16.md）：{sum(ok)}/{len(ok)} 逐位复现。", "",
          "| 设置 | key | 已知 | 本脚本 | 相同 |", "|---|---|---|---|---|"] + rows + [""]
    ic = ident_check()
    tot = {var: sum((c for (d, v, fn), c in ic.items() if v == var and fn == "preds_test.json"), Counter()) for var in ("__uniform", "__gt")}
    totv = {var: sum((c for (d, v, fn), c in ic.items() if v == var and fn == "preds_val.json"), Counter()) for var in ("__uniform", "__gt")}
    n_bh = sum(tot["__uniform"].values())
    L += [f"2. 旁路版的检测头不读这张图：每个 ctxbh run（3 个数据集 × band / box-mask / 伪 band × 10 seed × 5 折 = {n_bh} 个）"
          "推理时换成均匀图 / 真值图，`preds_test.json` 应与原 run 逐字节相同。"
          f"均匀图：{counter_text(tot['__uniform'])}；真值图：{counter_text(tot['__gt'])}"
          f"（`preds_val.json` 另报：均匀图 {counter_text(totv['__uniform'])}；真值图 {counter_text(totv['__gt'])}）。", "",
          "| 数据集 | 均匀图（preds_test） | 真值图（preds_test） |", "|---|---|---|"]
    for ds in dict.fromkeys(d for d, _, _ in ic):
        L.append(f"| {ds} | {counter_text(ic[(ds, '__uniform', 'preds_test.json')])} | {counter_text(ic[(ds, '__gt', 'preds_test.json')])} |")
    L.append("")
    plines = []
    for t in sorted(found, key=lambda t: KEYS.index(t) if t in KEYS else -1):
        for (ds, pre), d in found[t].items():
            cnt = Counter(f"{v:.4f}" for v in d.values())
            plines.append(f"| `{pre}{t}` | {ds} | " + "，".join(f"{v} M × {n}" for v, n in sorted(cnt.items())) + f" | {len(d)} |")
    L += ["3. 参数量（run_info.json 的 params_M，按训练它的 run 统计；fit / Voronoi / 换图不另外训练）：", "",
          "| 训练的 run | 数据集 | 取值 × run 数 | run 数 |", "|---|---|---|---|"] + plines + [""]
    rc = repro_check()
    L += [f"4. ctxb.py 拆成 \\_build_ctx / \\_detect 后，重训的 c_ba_ctxb_none seed 10 五折（runs_check）与已有 run 的 "
          f"`preds_test.json` 逐字节比较：{counter_text(rc)}（5 折）。", ""]
    incomplete = []
    for i, prim, title, ds, pre, seeds, off_runs, R, nrun, sel, prm in data:
        if i == 3:      # 与数据集 1 新标注 pipe 用同一批 run
            continue
        miss = [f"`{k}` {nrun[k]}/{NFOLD * len(seeds)}" for k in KEYS if len(R[k]) < len(seeds)]
        if miss:
            incomplete.append(f"{SET_SHORT[i]}：" + "、".join(miss))
    L += ["5. seed 不齐的组（已有 run 数 / 应有；run 文件齐但读取失败的 seed 也算不齐）：" + ("；".join(incomplete) if incomplete else "无") + "。", ""]

    # ───────── 各设置 ─────────
    for i, prim, title, ds, pre, seeds, off_runs, R, nrun, sel, prm in data:
        N = len(seeds)
        L += [f"## {title}", "", "| 行 | key | 参数 (M) | seed 数 | F1 | AP50 | P | R | val F1 |", "|---|---|---|---|---|---|---|---|---|"]
        for k, desc in ROWS:
            n = len(R[k])
            vals = [f"{mean(R, k, m):.3f}" for m in ("F1", "AP50", "P", "R", "valF1")] if n else ["（缺）"] * 5
            L.append(f"| {desc} | `{k}` | {prm[k]} | {n}/{N} | " + " | ".join(vals) + " |")
        L += ["", "旁路版 × 解码（测试 F1 / val F1；**粗体** = 验证选中的解码，val F1 最高、不看测试集；fit / Voronoi 的参数也在同一个合并验证集上选，"
              "它们的 val F1 偏乐观；val F1 按全部类别的验证目标，数据集 1 新标注里含 rebar，fit 在 rebar 上降分）：", "",
              "| 旁路版监督 | 网络 | fit | Voronoi | 验证选中 |", "|---|---|---|---|---|"]
        for arm, aname in BH_ARMS:
            c = [aname]
            for suf, _ in DECS:
                k = BH + arm + suf
                if not R[k]:
                    c.append("（缺）")
                    continue
                t = f"{fmt_mean(R, k, 'F1', seeds)} / {fmt_mean(R, k, 'valF1', seeds)}"
                c.append(f"**{t}**" if sel[BH + arm] == k else t)
            s = sel[BH + arm]
            c.append(DEC_NAME[s[len(BH + arm):]] if s else "未定（解码不全）")
            L.append("| " + " | ".join(c) + " |")
        L += ["", "| 分组 | 比较（A → B，Δ = B − A） | 说明 | n | ΔF1 [95% CI]，胜/负 | δ 分类 | ΔAP50 [95% CI]，胜/负 | ΔP | ΔR |",
              "|---|---|---|---|---|---|---|---|---|"]
        for grp, a, b, desc in PAIRS:
            ra, rb = resolve(a, sel), resolve(b, sel)
            n, p = compare(R, ra, rb, seeds)
            cmp = f"{name(a, sel)} → {name(b, sel)}"
            if p is None:
                L.append(f"| {grp} | {cmp} | {desc} | {n}/{N} | （缺） | | | | |")
                continue
            nn = f"{n}/{N}" + ("" if n == N else "（部分）")
            L.append(f"| {grp} | {cmp} | {desc} | {nn} | {v2.cell(p['F1'])} | {label(p['F1']['ci95'])} | {v2.cell(p['AP50'])} | "
                     f"{p['P']['delta_mean']:+.3f} | {p['R']['delta_mean']:+.3f} |")
        L.append("")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "bh16.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
