"""实验 14 汇总（本机，v2 划分）：定框 → 合并验证集选参 → 按 seed 配对。

    python eval_fl.py fit   --prefix c_ --seeds 0 1 2 3 4   # 各来源的拟合缓存（GPU 硬 fit，与 fit_seed 逐个相同，见 results/check_hard.md）
    python eval_fl.py softfit --prefix c_ --seeds 0 1 2 3 4 # 参考组：fl_band 的全软推理（fit_layer.fit_seeds_full_soft），写 runs/cache/fit_soft/
    python eval_fl.py build --prefix c_ --seeds 0 1 2 3 4   # 每个来源在同一网格上选参（10 → 这里是给定 seeds 的均值），写 <来源>_fitbox 的 run 目录
    python eval_fl.py table --prefix c_ --seeds 0 1 2 3 4   # → results/<prefix>s<n>.md

定框规则、参数网格与实验 1 / 12 相同：(t, s_seed, mode, NMS) ∈ T_GRID × SEED_GRID × MODES × NMS_GRID（180 组），
每组参数对每个 seed 算 5 折合并验证 F1，取 seed 均值最高的一组，全部 seed 共用；测试集不参与。
另写 <来源>_fitbox_fixed：固定用 <prefix>off_band_fitbox（现主方法）选中的那组参数。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared"):
    sys.path.insert(0, str(REV / p))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import fit_hyperbola as fh  # noqa: E402
import fit_layer as fl  # noqa: E402
from aggregate_cv import paired  # noqa: E402
from diag_strata import label_gt_boxes, match_detail  # noqa: E402
from infer_bandbox import NMS_GRID, nms  # noqa: E402
from refine_with_band import MODES, SEED_GRID, T_GRID, attn_to_band, input_hw  # noqa: E402

RUNS, DATA = HERE / "runs", REV / "shared" / "datasets_v2"
CACHE = RUNS / "cache"
FOLDS = range(5)
SOURCES = ("off_band", "off_boxmask", "fl_band", "fl_boxmask")
GRID = list(itertools.product(T_GRID, SEED_GRID, MODES, NMS_GRID))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DS_OF = {"c_": "ds2", "t_": "ds2", "d1_s224_": "ds1"}


def run_dir(ds, exp, f, s):
    return RUNS / ds / exp / f"f{f}_seed{s}"


def fit_path(exp, t, f, s, ph, kind="fit"):
    return CACHE / kind / exp / str(t) / f"f{f}_seed{s}_{ph}.json"


# ───────────────────────── 拟合缓存 ─────────────────────────
def fit_all(prefix, seeds, sources=SOURCES):
    fh.configure_slopes(DS_OF[prefix])
    n = 0
    for src in sources:
        exp = prefix + src
        for f, s, ph in itertools.product(FOLDS, seeds, ("val", "test")):
            cd = CACHE / exp / f"f{f}_seed{s}"
            todo = [t for t in T_GRID if not fit_path(exp, t, f, s, ph).exists()]
            if not todo:
                continue
            dets = json.load(open(cd / f"dets_{ph}.json")); metas = json.load(open(cd / f"meta_{ph}.json"))
            z = np.load(cd / f"attn_{ph}.npz"); attn = {k: z[k].astype(np.float32) for k in z.files}
            stems = sorted(dets)
            for t in todo:
                bands = np.stack([attn_to_band(attn[st], t, input_hw(metas[st])) for st in stems])
                img, boxes, keys = [], [], []
                for i, st in enumerate(stems):
                    sx, sy = metas[st]["scale"]
                    if not bands[i].any():
                        continue
                    for j, d in enumerate(dets[st]):
                        if d[4] >= min(SEED_GRID):
                            img.append(i); boxes.append((d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy)); keys.append((st, j))
                res = fl.fit_seeds_gpu(fl.maps_from_band(bands, DEV), img, boxes) if boxes else []
                out = {st: {} for st in stems}
                H, W = bands.shape[1:]
                for (st, j), r in zip(keys, res):
                    out[st][str(j)] = None if r is None else {"box": fh.fit_box(r, H, W), "xv": r["xv"], "yv": r["yv"], "slope": r["slope"],
                                                              "thick": r["thick"], "support": r["support"]}
                p = fit_path(exp, t, f, s, ph); p.parent.mkdir(parents=True, exist_ok=True)
                json.dump(out, open(p, "w"))
                n += 1
        print(f"fit {exp} done ({n} files so far)", flush=True)


def softfit_all(prefix, seeds, sources=("fl_band",)):
    """全软推理的拟合缓存，格式同 fit_all（每个检测 {box, support} 或 None）。band 全空（A > t 没有像素）的图不拟合，同硬版本。"""
    fh.configure_slopes(DS_OF[prefix])
    for src in sources:
        exp = prefix + src
        for f, s, ph in itertools.product(FOLDS, seeds, ("val", "test")):
            cd = CACHE / exp / f"f{f}_seed{s}"
            todo = [t for t in T_GRID if not fit_path(exp, t, f, s, ph, "fit_soft").exists()]
            if not todo:
                continue
            dets = json.load(open(cd / f"dets_{ph}.json")); metas = json.load(open(cd / f"meta_{ph}.json"))
            z = np.load(cd / f"attn_{ph}.npz")
            stems = sorted(dets)
            hw = input_hw(metas[stems[0]])
            A_up = fl.upsample(torch.from_numpy(np.stack([z[st].astype(np.float32) for st in stems])).to(DEV), hw)
            for t in todo:
                img, boxes, keys = [], [], []
                for i, st in enumerate(stems):
                    sx, sy = metas[st]["scale"]
                    if not bool((A_up[i] > t).any()):
                        continue
                    for j, d in enumerate(dets[st]):
                        if d[4] >= min(SEED_GRID):
                            img.append(i); boxes.append((d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy)); keys.append((st, j))
                res = fl.fit_seeds_full_soft(A_up, t, img, boxes) if boxes else []
                out = {st: {} for st in stems}
                for (st, j), r in zip(keys, res):
                    out[st][str(j)] = r
                p = fit_path(exp, t, f, s, ph, "fit_soft"); p.parent.mkdir(parents=True, exist_ok=True)
                json.dump(out, open(p, "w"))
        print(f"softfit {exp} done", flush=True)


# ───────────────────────── 选参 ─────────────────────────
_GT = {}


def gt(ds, f):
    if (ds, f) not in _GT:
        _GT[(ds, f)] = json.load(open(DATA / f"{ds}_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))
    return _GT[(ds, f)]


def transform(exp, cfg, f, s, ph, mem, kind="fit"):
    t, s_seed, mode, nms_thr = cfg
    key = (exp, f, s, ph)
    if key not in mem:
        cd = CACHE / exp / f"f{f}_seed{s}"
        mem[key] = (json.load(open(cd / f"dets_{ph}.json")), json.load(open(cd / f"meta_{ph}.json")))
    dets, metas = mem[key]
    fk = key + (t, kind)
    if fk not in mem:
        mem[fk] = json.load(open(fit_path(exp, t, f, s, ph, kind)))
    fits = mem[fk]
    return {st: nms(fh.apply_fits(d, fits[st], metas[st]["scale"], s_seed, mode), nms_thr) for st, d in dets.items()}


def pooled(ds, preds_by_fold, ph):
    sc, tp, n = [], [], 0
    for f in FOLDS:
        a, b, k = ev.collect(preds_by_fold[f], gt(ds, f)[ph]); sc.append(a); tp.append(b); n += k
    return np.concatenate(sc), np.concatenate(tp), n


def write_runs(ds, src_exp, variant, cfg, seeds, mem, note, kind="fit"):
    for s in seeds:
        for f in FOLDS:
            rd = run_dir(ds, variant, f, s); rd.mkdir(parents=True, exist_ok=True)
            for ph in ("val", "test"):
                json.dump(transform(src_exp, cfg, f, s, ph, mem, kind), open(rd / f"preds_{ph}.json", "w"))
            info = json.load(open(run_dir(ds, src_exp, f, s) / "run_info.json", encoding="utf-8"))
            info.update(exp=variant, source_exp=src_exp, fitbox={"config": list(cfg), "selection": note})
            json.dump(info, open(rd / "run_info.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            ev.evaluate_run(rd, DATA / f"{ds}_f{f}_s100_hbatbox")


def build(prefix, seeds, sources=SOURCES):
    ds = DS_OF[prefix]
    chosen_p = RUNS / f"chosen_{prefix}s{len(seeds)}.json"
    chosen = json.load(open(chosen_p, encoding="utf-8")) if chosen_p.exists() else {}
    jobs = [(prefix + src, "fit", f"{prefix}{src}_fitbox") for src in sources]
    if "fl_band" in sources and (CACHE / "fit_soft" / f"{prefix}fl_band").exists():
        jobs.append((f"{prefix}fl_band", "fit_soft", f"{prefix}fl_band_softfit"))
    for exp, kind, variant in jobs:
        mem = {}
        val = {c: [] for c in GRID}
        for s in seeds:
            for c in GRID:
                pv = {f: transform(exp, c, f, s, "val", mem, kind) for f in FOLDS}
                val[c].append(ev.select_conf(*pooled(ds, pv, "val"))[1])
        best = max(GRID, key=lambda c: np.mean(val[c]))
        chosen[variant] = {"config": list(best), "val_F1_mean": float(np.mean(val[best])),
                           "top5": [[list(c), float(np.mean(val[c]))] for c in sorted(GRID, key=lambda c: -np.mean(val[c]))[:5]]}
        write_runs(ds, exp, variant, best, seeds, mem, f"global on pooled val F1, mean over seeds {seeds}", kind)
        print(f"{variant}: {best}  val F1 {np.mean(val[best]):.4f}", flush=True)
        json.dump(chosen, open(chosen_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    fixed = tuple(chosen[f"{prefix}off_band_fitbox"]["config"])
    for src in [x for x in ("fl_band", "fl_boxmask", "off_boxmask") if x in sources]:
        exp = prefix + src
        write_runs(ds, exp, f"{exp}_fitbox_fixed", fixed, seeds, {}, f"fixed = {prefix}off_band_fitbox 选中的参数")
    print("build done", flush=True)


# ───────────────────────── 表 ─────────────────────────
ROWS = [("off_none", "无 attention"), ("off_band", "原 band 融合（网络直接输出）"), ("off_boxmask", "原 box-mask 融合（网络直接输出）"),
        ("fl_band", "拟合层训练，band（网络直接输出）"), ("fl_boxmask", "拟合层训练，box-mask（网络直接输出）"),
        ("off_boxmask_fitbox", "box-mask + fit（现有对照）"), ("off_band_fitbox", "band + fit（现主方法）"),
        ("fl_boxmask_fitbox", "`fl_boxmask` + fit（对照）"), ("fl_band_fitbox", "**`fl_band` + fit（本实验的方法）**"),
        ("off_boxmask_fitbox_fixed", "box-mask + fit，固定用现主方法的参数"),
        ("fl_boxmask_fitbox_fixed", "`fl_boxmask` + fit，固定用现主方法的参数"), ("fl_band_fitbox_fixed", "`fl_band` + fit，固定用现主方法的参数"),
        ("fl_band_softfit", "`fl_band` 全软推理（参考）")]
NAME = dict(ROWS)
PAIRS = [("off_none", "off_band_fitbox", "开工前提：现主方法好于无 attention"),
         ("off_boxmask_fitbox", "off_band_fitbox", "开工前提：现主方法好于 box-mask + fit"),
         ("off_band_fitbox", "fl_band_fitbox", "**主判断：达到 / 超过现主方法**"),
         ("fl_boxmask_fitbox", "fl_band_fitbox", "**是不是 band 的作用**"),
         ("off_band_fitbox", "fl_band_fitbox_fixed", "同上，固定参数"),
         ("off_boxmask_fitbox", "fl_boxmask_fitbox", "拟合损失对 box-mask 的作用"),
         ("fl_band_fitbox", "fl_band_softfit", "参考：全软推理对硬 fit"),
         ("off_band", "fl_band", "网络直接输出：拟合损失对 band 组"),
         ("off_boxmask", "fl_boxmask", "网络直接输出：拟合损失对 box-mask 组")]


def seed_eval(ds, exp, s, labels):
    """5 折合并：验证集选阈值，测试 F1 / AP50，成簇 / 单个目标的 recall。"""
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    preds_test, gts = {}, {}
    for f in FOLDS:
        rd = run_dir(ds, exp, f, s); g = gt(ds, f)
        a, b, n = ev.collect(json.load(open(rd / "preds_val.json")), g["val"]); sv.append(a); tv.append(b); nv += n
        pt = json.load(open(rd / "preds_test.json"))
        a, b, n = ev.collect(pt, g["test"]); st.append(a); tt.append(b); nt += n
        preds_test.update(ev.clip_preds(pt, g["test"])); gts.update(g["test"])
    conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    hit = defaultdict(lambda: [0, 0])
    for stem, item in gts.items():
        matched, *_ = match_detail(preds_test.get(stem, []), item["boxes"], conf)
        for j in range(len(item["boxes"])):
            k = labels[(stem, j)]["grouped"]
            hit[k][0] += matched[j] is not None; hit[k][1] += 1
    return {"F1": ev.prf_at(st, tt, nt, conf)["F1"], "AP50": float(ev.ap50(st, tt, nt)), "n": nt,
            "rec_grouped": hit["grouped(official box has >=2 bands)"][0] / max(hit["grouped(official box has >=2 bands)"][1], 1),
            "rec_alone": hit["alone"][0] / max(hit["alone"][1], 1), "n_grouped": hit["grouped(official box has >=2 bands)"][1], "n_alone": hit["alone"][1]}


def band_iou(ds, exp, s):
    return float(np.mean([json.load(open(run_dir(ds, exp, f, s) / "run_info.json", encoding="utf-8"))["attn_band_iou"]["test"] for f in FOLDS]))


def cell(p):
    return f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}"


def table(prefix, seeds):
    ds = DS_OF[prefix]
    labels, n_unknown = label_gt_boxes({st: it for f in FOLDS for st, it in gt(ds, f)["test"].items()})
    R = {}
    for k, _ in ROWS:
        if all((run_dir(ds, prefix + k, f, s) / "preds_test.json").exists() for f in FOLDS for s in seeds):
            R[k] = [seed_eval(ds, prefix + k, s, labels) for s in seeds]
    first = next(iter(R.values()))[0]
    L = [f"# 实验 14 结果预览：{prefix}（v2 划分，5 折合并，seed {seeds}，本机 RTX 5060 Ti）", "",
         f"F1 / AP50：IoU 0.5，合并验证集选阈值。测试目标 {first['n']} 个（成簇 {first['n_grouped']}、单个 {first['n_alone']}）。"
         f"**只有 {len(seeds)} 个 seed，是预览；判断规则以 10 seeds 为准。**", "",
         "| 方法 | F1 | AP50 | recall 成簇 | recall 单个 |", "|---|---|---|---|---|"]
    for k, name in ROWS:
        if k in R:
            m = lambda key: np.mean([x[key] for x in R[k]])  # noqa: E731
            L.append(f"| {name} | {m('F1'):.3f} | {m('AP50'):.3f} | {m('rec_grouped'):.3f} | {m('rec_alone'):.3f} |")
    L += ["", "| 配对（B − A） | 用途 | ΔF1 [95% CI]，胜/负 | ΔAP50 [95% CI]，胜/负 | Δrecall 成簇 |", "|---|---|---|---|---|"]
    for a, b, why in PAIRS:
        if a in R and b in R:
            L.append(f"| {NAME[a]} → {NAME[b]} | {why} | " + " | ".join(
                cell(paired([x[m] for x in R[a]], [x[m] for x in R[b]])) for m in ("F1", "AP50", "rec_grouped")) + " |")
    L += ["", "## 测试集 band IoU（注意力图 > 0.5 对标注掩码，5 折平均）", "", "| 组 | band IoU |", "|---|---|"]
    bi = {}
    for k in SOURCES:
        if all((run_dir(ds, prefix + k, f, s) / "run_info.json").exists() for f in FOLDS for s in seeds):
            bi[k] = [band_iou(ds, prefix + k, s) for s in seeds]
            L.append(f"| {k} | {np.mean(bi[k]):.3f} |")
    for a, b in (("off_band", "fl_band"), ("off_boxmask", "fl_boxmask")):
        if a in bi and b in bi:
            L.append(f"| Δ {a} → {b} | {cell(paired(bi[a], bi[b]))} |")
    cp = RUNS / f"chosen_{prefix}s{len(seeds)}.json"
    if cp.exists():
        L += ["", "## 选中的定框参数 (t, s_seed, mode, NMS)", "", "| 变体 | 参数 | 合并验证 F1 |", "|---|---|---|"]
        L += [f"| {k} | {tuple(c['config'])} | {c['val_F1_mean']:.3f} |" for k, c in json.load(open(cp, encoding="utf-8")).items()]
    L += ["", "## 拟合层训练记录（最后一轮，5 折 × seed 平均）", "", "| 组 | 拟合损失 | 参与拟合的目标比例 | 种子框 GIoU | 合并框 GIoU | top-128 权重占比 | 每轮秒数（60 轮后） |",
          "|---|---|---|---|---|---|---|"]
    import csv
    for k in ("fl_band", "fl_boxmask"):
        rows = []
        for f in FOLDS:
            for s in seeds:
                p = run_dir(ds, prefix + k, f, s) / "train_log.csv"
                if p.exists():
                    log = list(csv.DictReader(open(p, encoding="utf-8")))
                    last = log[-1]
                    sec = np.mean([float(r["sec"]) for r in log[60:]])
                    nf, ns = float(last["n_fit"]), float(last["n_skip"])
                    rows.append([float(last["fit_loss"]), nf / max(nf + ns, 1), float(last["giou_seed"] or "nan"), float(last["giou_merged"] or "nan"),
                                 float(last["top_mass"] or "nan"), sec])
        if rows:
            a = np.nanmean(np.array(rows), 0)
            L.append(f"| {k} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} | {a[4]:.3f} | {a[5]:.1f} |")
    L.append(f"\nGT 框没对上 HBAT 目标（成簇标签 unknown）：{n_unknown} 个")
    txt = "\n".join(L)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{prefix}s{len(seeds)}.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "softfit", "build", "table"])
    ap.add_argument("--prefix", default="c_", choices=list(DS_OF))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--sources", nargs="+", default=list(SOURCES), choices=SOURCES)
    a = ap.parse_args()
    if a.stage == "table":
        table(a.prefix, a.seeds)
    else:
        {"fit": fit_all, "build": build, "softfit": softfit_all}[a.stage](a.prefix, a.seeds, a.sources)
