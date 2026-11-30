"""实验 10：网络是靠双曲线本身、还是靠背景做判断（只做推理，用已有模型）。

band 标注把回波和背景在像素上分开，所以可以编辑测试图后重新推理：
  orig    原图（检查：预测应与训练时导出的 preds_test.json 相同）
  erase   抹掉全部双曲线、背景不动（实验 5 的 α = 0）           → 还报出来的检测 = 靠背景报的
  flat    保留双曲线、背景换成只有水平层位的平背景              → 还能认出来 = 靠双曲线本身
  swap1/2 保留双曲线、背景换成同一折另一张测试图（它的目标先抹掉）→ 同上，背景是真实的另一张图

    python probe.py build
    python probe.py infer [--arms ...]   # → runs/<arm>/f<fold>_seed<seed>/preds_<kind>.json
    python probe.py saliency [--arms ...]  # 不改图：每个目标在它的检测格上的分数对输入求梯度，看依据有多少落在它自己的 band 上
    python probe.py eval                 # → results/probe.md
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("shared", "exp1_basic", "exp0", "exp5_signal_edit", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
import signal_edit as se  # noqa: E402

KINDS = ("orig", "erase", "flat", "swap1", "swap2")
EDIT = dict(tail_k=1.0, thick=1.25, noise="gauss")
EDITED = HERE / "edited"
E1, E9 = REV / "exp1_basic" / "runs_cv" / "ds2", REV / "exp9_band_guided_nl" / "runs" / "ds2"
ARMS = {  # 名字 -> (run 根目录, 说明)
    "baseline": (E1 / "hbatbox_flipfix_none", "无 attention（baseline）"),
    "band_fusion": (E1 / "hbatbox_flipfix_abs", "原 band 融合（论文方法）"),
    "boxmask_fusion": (E1 / "hbatbox_flipfix_boxmask", "原 box-mask 融合"),
    "nl_plain": (E9 / "c_nl_none", "普通 Non-local（不用 band）"),
    "band_nl": (E9 / "c_nl_band", "原 band 融合 + 普通 Non-local"),
    "band_weight": (E9 / "c_bias_band", "band 当注意力权重"),
    "boxmask_weight": (E9 / "c_bias_boxmask", "box-mask 当注意力权重"),
    "unsup_weight": (E9 / "c_bias_unsup", "不监督的图当注意力权重"),
    "strict_band": (E9 / "c_strict_band", "band 当注意力权重（严格：几乎只从 band 取信息）"),
    "strict_boxmask": (E9 / "c_strict_boxmask", "box-mask 当注意力权重（严格）"),
    "strict_unsup": (E9 / "c_strict_unsup", "不监督的图当注意力权重（严格）"),
}
PAIRS = [("baseline", "band_fusion"), ("baseline", "nl_plain"), ("baseline", "band_nl"), ("baseline", "band_weight"),
         ("nl_plain", "band_nl"), ("nl_plain", "band_weight"), ("boxmask_weight", "band_weight"), ("unsup_weight", "band_weight"),
         ("boxmask_fusion", "band_fusion"),
         ("baseline", "strict_band"), ("nl_plain", "strict_band"), ("band_weight", "strict_band"),
         ("strict_boxmask", "strict_band"), ("strict_unsup", "strict_band")]


# ───────────────────────── build ─────────────────────────
def save(arr, kind, stem):
    d = EDITED / kind
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8), "L").save(d / f"{stem}.png")


def cmd_build(args):
    items = se.test_items()
    objs = {stem: se.band_objects(g) for _, stem, _, g in items}
    img = {stem: se.load_gray(path) for _, stem, path, _ in items}
    clean = {stem: len(objs[stem]) == len(g["boxes"]) for _, stem, _, g in items}       # 全部目标都有 band 参数 → 能抹干净
    erased = {stem: se.edit(img[stem], objs[stem], 0.0, seed=zlib.crc32(stem.encode()), **EDIT) for stem in img}
    info = {"edit": EDIT, "targets": {}}
    for fold in range(5):
        stems = [s for f, s, _, _ in items if f == fold]
        partners = [s for s in stems if clean[s]]
        for stem in stems:
            I, o = img[stem], objs[stem]
            rng = np.random.default_rng(zlib.crc32(stem.encode()) + 1)
            save(I, "orig", stem)
            save(erased[stem], "erase", stem)
            if o:
                M = np.clip(np.sum([se.target_mask(x, EDIT["tail_k"], EDIT["thick"]) for x in o], 0), 0, 1)
                excl = binary_dilation(M > 0, iterations=3)
                L = se.background(I, excl)
                m = np.clip(gaussian_filter(M, 1.0), 0, 1)
                echo = m * (I - L)                                   # 双曲线回波（含下面的振铃）
                sig = se.noise_sigma(I - L, excl)
                rows = [np.median(I[y, ~excl[y]]) if (~excl[y]).sum() >= 3 else np.nan for y in range(I.shape[0])]
                rows = np.asarray(rows)
                ok = np.flatnonzero(~np.isnan(rows))
                rows = np.interp(np.arange(len(rows)), ok, rows[ok])
                save(rows[:, None] + echo + (1.0 - m) * rng.normal(0.0, sig, I.shape), "flat", stem)
            else:
                echo = np.zeros_like(I)
                save(erased[stem], "flat", stem)
            others = [s for s in partners if s != stem]
            i0 = sum(s < stem for s in others)
            ps = [others[(i0 + k) % len(others)] for k in (0, len(others) // 2)]
            for k, pstem in enumerate(ps, 1):
                save(erased[pstem] + echo, f"swap{k}", stem)
            info["targets"][stem] = {"fold": fold, "n_band": len(o), "clean": bool(clean[stem]), "partners": ps}
    json.dump(info, open(EDITED / "info.json", "w"), indent=1)
    print("edited", len(info["targets"]), "images ×", len(KINDS), "→", EDITED, "| clean images:", sum(clean.values()))


# ───────────────────────── infer ─────────────────────────
def load_model(rd):
    import torch
    import train_basic as tb
    ri = json.load(open(rd / "run_info.json", encoding="utf-8"))
    if "method" in ri:                                   # 实验 9
        import train_nl as nl
        nl.EPS = ri.get("eps", 0.02)
        model = nl.build(ri["method"], ri["arm"], ri["seed"])
    else:                                                # 实验 1
        A = ri["args"]
        model = tb.build_model(A["mode"] == "abs", A["fuse"], A["seed"], oracle=False, det_stride=A["det_stride"],
                               attn_arch=A["attn_head"], generic=A.get("attn_block", "none"))
    model.load_state_dict(torch.load(rd / "final.pth", map_location=tb.device))
    return model.eval()


def cmd_infer(args):
    import torch
    import train_basic as tb
    info = json.load(open(EDITED / "info.json"))
    by_fold = {}
    for stem, t in info["targets"].items():
        by_fold.setdefault(t["fold"], []).append(stem)
    worst = 0.0
    for arm in args.arms:
        for rd in sorted(ARMS[arm][0].glob("f*_seed*")):
            out = HERE / "runs" / arm / rd.name
            if (out / f"preds_{KINDS[-1]}.json").exists():
                continue
            fold = int(rd.name.split("_")[0][1:])
            model = load_model(rd)
            out.mkdir(parents=True, exist_ok=True)
            for kind in KINDS:
                preds = {}
                with torch.no_grad():
                    for s in sorted(by_fold[fold]):
                        x = np.array(Image.open(EDITED / kind / f"{s}.png").convert("L").resize((224, 224), Image.BILINEAR), np.float32) / 255.0
                        preds[s], _ = tb.predict(model, torch.from_numpy(x)[None, None], {"scale": (1.0, 1.0)}, 0.001, 50)
                json.dump(preds, open(out / f"preds_{kind}.json", "w"))
                if kind == "orig":
                    ref = json.load(open(rd / "preds_test.json"))
                    assert all(len(ref[s]) == len(preds[s]) for s in preds), f"{arm}/{rd.name}: 原图检测数与 preds_test.json 不同"
                    worst = max([worst] + [abs(a - b) for s in preds for p, q in zip(ref[s], preds[s]) for a, b in zip(p, q)])
        print(f"{arm} done（原图与 preds_test.json 的最大差 {worst:.2e}）", flush=True)


# ───────────────────────── saliency ─────────────────────────
def cmd_saliency(args):
    """每个 band 目标：它的检测格（框中心格，与训练时相同）的 logit 对输入图求梯度，|梯度| 当作"判断依据"。
    记录依据落在自己 band（编辑用的同一个区域：含下方振铃、厚度 × 1.25）、自己框内的占比，以及这两个区域的面积占比。"""
    import torch
    import train_basic as tb
    items = se.test_items()
    for arm in args.arms:
        for rd in sorted(ARMS[arm][0].glob("f*_seed*")):
            out = HERE / "runs" / arm / rd.name / "saliency.json"
            if out.exists():
                continue
            fold = int(rd.name.split("_")[0][1:])
            model = load_model(rd).float()
            rows = []
            for f, stem, path, g in items:
                objs = se.band_objects(g) if f == fold else []
                if not objs:
                    continue
                x = torch.from_numpy(np.array(Image.open(path).convert("L").resize((224, 224), Image.BILINEAR), np.float32) / 255.0)
                x = x[None, None].to(tb.device).requires_grad_(True)
                logit = model(x)[0]
                for j, o in enumerate(objs):
                    hb = se.hbat.hyperbola_to_bbox(o, (224, 224))
                    if hb is None:
                        continue
                    x1, y1, x2, y2 = hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"]
                    xi, yi = int(np.clip(round((x1 + x2) / 16.0), 0, 27)), int(np.clip(round((y1 + y2) / 16.0), 0, 27))
                    grad, = torch.autograd.grad(logit[0, 0, yi, xi], x, retain_graph=True)
                    sal = grad[0, 0].abs().cpu().numpy().astype(np.float64)
                    own = se.target_mask(o, EDIT["tail_k"], EDIT["thick"]) > 0.5
                    box = np.zeros((224, 224), bool)
                    box[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
                    tot = sal.sum() + 1e-30
                    rows.append({"stem": stem, "j": j, "own": float(sal[own].sum() / tot), "box": float(sal[box].sum() / tot),
                                 "area_own": float(own.mean()), "area_box": float(box.mean()), "score": float(torch.sigmoid(logit[0, 0, yi, xi]))})
            out.parent.mkdir(parents=True, exist_ok=True)
            json.dump(rows, open(out, "w"))
        print(f"{arm} saliency done", flush=True)


# ───────────────────────── eval ─────────────────────────
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def hits(preds, gts, conf, thr=0.3, k=None):
    """分数 ≥ conf 的检测（k：只取分数最高的 k 个）按分数降序、各配 IoU 最大的未配 GT。返回 (每个 GT 配到的分数或 None, 没配上的检测数)。"""
    got, fp = [None] * len(gts), 0
    for p in sorted([[min(max(v, 0.0), 224.0) for v in p[:4]] + [p[4]] for p in preds if p[4] >= conf], key=lambda p: -p[4])[:k]:
        best, bj = 0.0, -1
        for j, g in enumerate(gts):
            if got[j] is None and iou(p, g) > best:
                best, bj = iou(p, g), j
        if best >= thr:
            got[bj] = p[4]
        else:
            fp += 1
    return got, fp


def auc(pos, neg):
    """P(真目标的分数 > 背景的分数)，平局算一半。"""
    pos, neg = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


METRICS = ["依据落在自己 band 上的占比", "band 内外每像素依据之比", "原图 recall", "平背景保留率", "换背景保留率", "保留率（平 + 换，平均）",
           "保留率（每图前 2 个检测，不依赖阈值）", "平背景每图误报", "换背景后每图误报", "抹掉后每图误报", "抹掉后原位置仍报", "真目标对背景的可分性（AUC）"]


def seed_metrics(arm, seed, gt, bgt, info):
    import evaluate as ev
    src = ARMS[arm][0]
    sv, tv, nv = [], [], 0
    for f in range(5):
        a, b, n = ev.collect(json.load(open(src / f"f{f}_seed{seed}" / "preds_val.json")), gt[f]["val"]); sv.append(a); tv.append(b); nv += n
    conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    P = {k: {} for k in KINDS}
    for f in range(5):
        for k in KINDS:
            P[k].update(json.load(open(HERE / "runs" / arm / f"f{f}_seed{seed}" / f"preds_{k}.json")))
    n_band = sum(len(v) for v in bgt.values())
    with_band0 = [s for s, g in bgt.items() if g]
    found = {k: {s: hits(P[k][s], g, conf) for s, g in bgt.items()} for k in ("orig", "flat", "swap1", "swap2")}
    rec = {k: sum(x is not None for got, _ in found[k].values() for x in got) / n_band for k in found}
    kept, base = {"flat": 0, "swap1": 0, "swap2": 0}, 0
    for s in bgt:
        for j, x in enumerate(found["orig"][s][0]):
            if x is not None:
                base += 1
                for k in kept:
                    kept[k] += found[k][s][0][j] is not None
    keep_flat, keep_swap = kept["flat"] / max(base, 1), (kept["swap1"] + kept["swap2"]) / max(2 * base, 1)
    # 不依赖阈值的核对：每图只看分数最高的 2 个检测
    top = {k: {s: hits(P[k][s], g, 0.0, k=2)[0] for s, g in bgt.items()} for k in ("orig", "flat", "swap1", "swap2")}
    b2 = sum(x is not None for s in bgt for x in top["orig"][s])
    k2 = sum(top[k][s][j] is not None for s in bgt for j, x in enumerate(top["orig"][s]) if x is not None for k in ("flat", "swap1", "swap2"))
    flat_fp = np.mean([found["flat"][s][1] for s in with_band0])
    sal = [r for f in range(5) for r in json.load(open(HERE / "runs" / arm / f"f{f}_seed{seed}" / "saliency.json"))]
    own, area = np.mean([r["own"] for r in sal]), np.mean([r["area_own"] for r in sal])
    with_band = [s for s, g in bgt.items() if g]
    clean = [s for s, t in info["targets"].items() if t["clean"]]
    erase_fp = np.mean([sum(p[4] >= conf for p in P["erase"][s]) for s in clean])
    still = sum(x is not None for s in clean for x in hits(P["erase"][s], bgt[s], conf)[0]) / max(sum(len(bgt[s]) for s in clean), 1)
    # 可分性：原图上每个目标配到的最高分（没配到 = 0，不设阈值）对 抹掉后每张图的最高分
    pos = [x or 0.0 for s in clean for x in hits(P["orig"][s], bgt[s], 0.0)[0]]
    neg = [max([p[4] for p in P["erase"][s]], default=0.0) for s in clean]
    return {"依据落在自己 band 上的占比": float(own), "band 内外每像素依据之比": float((own / area) / ((1 - own) / (1 - area))),
            "原图 recall": rec["orig"], "平背景保留率": keep_flat, "换背景保留率": keep_swap,
            "保留率（平 + 换，平均）": (keep_flat + 2 * keep_swap) / 3, "保留率（每图前 2 个检测，不依赖阈值）": k2 / max(3 * b2, 1),
            "平背景每图误报": float(flat_fp),
            "换背景后每图误报": np.mean([found[k][s][1] for k in ("swap1", "swap2") for s in with_band]),
            "抹掉后每图误报": float(erase_fp), "抹掉后原位置仍报": still, "真目标对背景的可分性（AUC）": auc(pos, neg), "阈值": float(conf)}


def cmd_eval(args):
    from aggregate_cv import paired
    import bench
    info = json.load(open(EDITED / "info.json"))
    DS = REV / "shared" / "datasets"
    gt = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}
    bgt = {s: bench.band_gt(gt[f]["test"][s]) for f in range(5) for s in gt[f]["test"]}
    arms = [a for a in args.arms if (HERE / "runs" / a).exists()]
    R = {a: {s: seed_metrics(a, s, gt, bgt, info) for s in range(10)
             if all((HERE / "runs" / a / f"f{f}_seed{s}" / n).exists() for f in range(5) for n in (f"preds_{KINDS[-1]}.json", "saliency.json"))}
         for a in arms}
    n_band = sum(len(v) for v in bgt.values())
    L = [f"# 实验 10：靠双曲线本身还是靠背景（5 折合并 131 张、{n_band} 个 band 目标，{len(next(iter(R.values())))} seeds，只做推理）", "",
         "阈值 = 各模型在干净验证集上选的阈值（不随编辑变）；IoU ≥ 0.3 算认出来。", "",
         "| 模型 | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for a in arms:
        L.append(f"| {ARMS[a][1]} | " + " | ".join(f"{np.mean([x[m] for x in R[a].values()]):.3f}" for m in METRICS) + " |")
    L += ["", "| 配对（B − A） | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for a, b in PAIRS:
        if a in R and b in R:
            seeds = sorted(set(R[a]) & set(R[b]))
            cells = []
            for m in METRICS:
                p = paired([R[a][s][m] for s in seeds], [R[b][s][m] for s in seeds])
                cells.append(f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}")
            L.append(f"| {ARMS[a][1]} → {ARMS[b][1]} | " + " | ".join(cells) + " |")
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "probe.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "infer", "saliency", "eval"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    a = ap.parse_args()
    {"build": cmd_build, "infer": cmd_infer, "saliency": cmd_saliency, "eval": cmd_eval}[a.stage](a)
