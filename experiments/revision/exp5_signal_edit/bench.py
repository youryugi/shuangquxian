"""实验 5 benchmark：在信号编辑后的测试图上重新推理，看各方法随回波强度 α 下降找回已标注目标的能力。

  build : 每张测试图（5 折合并 = 131 张）的所有 band 目标按同一 α 编辑（tail_k = 1、厚度 × 1.25、高斯噪声补偿），
          存 edited/a<α>/<stem>.png。α = 1 是原图（灰度、无损）。6 个没有 band 参数的目标不编辑，也不计入 recall。
  infer : models/ds2/<arm>/f<fold>_seed<seed>/final.pth 在本折测试图的每个 α 上推理 → 同目录 bench/preds_a<α>.json；
          α = 1 的预测与训练时导出的 preds_test.json 比对（同一台机器应逐位一致）。
  eval  : 指标（seed 内 5 折合并，seed 间配对）→ results/bench.md
          R@K：每图取分数最高的 K 个检测，找回多少被编辑的 band 目标（IoU ≥ 0.3 = 找到了；0.5 另报）
          R@thr：干净验证集上选的阈值下的 recall（阈值不随 α 变，模拟部署）；FP/图同阈值
          α = 0（目标被抹掉）：原位置仍被检出（IoU ≥ 0.3、分数 ≥ 阈值）的比例 = 靠上下文"脑补"的程度

    python bench.py build
    python bench.py infer [--arms ...]
    python bench.py eval
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "shared")); sys.path.insert(0, str(REV / "exp1_basic")); sys.path.insert(0, str(REV / "exp0")); sys.path.insert(0, str(HERE))
import signal_edit as se  # noqa: E402

ALPHAS = [1.0, 0.6, 0.4, 0.3, 0.2, 0.0]
EDIT = dict(tail_k=1.0, thick=1.25, noise="gauss")
EDITED = HERE / "edited"
MODELS = HERE / "models" / "ds2"
ARMS = {  # arm -> 类型
    "hbatbox_flipfix_none": "exp1", "hbatbox_flipfix_abs": "exp1", "hbatbox_flipfix_boxmask": "exp1",
    "curve_local": "exp0", "curve_hough": "exp0",
    "cf_band": "exp1", "cf_band_noremove": "exp1", "cf_box": "exp1",
}
LABEL = {"hbatbox_flipfix_none": "框检测器 baseline", "hbatbox_flipfix_abs": "+ band attention", "hbatbox_flipfix_boxmask": "+ box-mask attention",
         "curve_local": "曲线检测器 local", "curve_hough": "曲线检测器 hough",
         "cf_band": "+ counterfactual（band）", "cf_band_noremove": "+ 只变弱不抹掉（band）", "cf_box": "+ counterfactual（框）"}
PAIRS = [("hbatbox_flipfix_none", "hbatbox_flipfix_abs"), ("hbatbox_flipfix_boxmask", "hbatbox_flipfix_abs"),
         ("hbatbox_flipfix_none", "curve_local"), ("curve_local", "curve_hough"),
         ("hbatbox_flipfix_none", "cf_band"), ("cf_box", "cf_band"), ("cf_band_noremove", "cf_band"), ("hbatbox_flipfix_none", "cf_box")]
akey = lambda a: f"a{a:g}"


# ───────────────────────── build ─────────────────────────
def cmd_build(args):
    info = {"alphas": ALPHAS, "edit": EDIT, "targets": {}}
    for f, stem, path, g in se.test_items():
        objs = se.band_objects(g)
        I = se.load_gray(path)
        info["targets"][stem] = {"fold": f, "n_band": len(objs), "n_gt": len(g["boxes"])}
        for a in ALPHAS:
            d = EDITED / akey(a); d.mkdir(parents=True, exist_ok=True)
            E = se.edit(I, objs, a, seed=zlib.crc32(stem.encode()), **EDIT)
            Image.fromarray(np.round(E * 255).astype(np.uint8), "L").save(d / f"{stem}.png")
    json.dump(info, open(EDITED / "info.json", "w"), indent=1)
    print("edited", len(info["targets"]), "images ×", len(ALPHAS), "α →", EDITED)


# ───────────────────────── infer ─────────────────────────
def load_img(p):
    return np.array(Image.open(p).convert("L").resize((224, 224), Image.BILINEAR), np.float32) / 255.0


def infer_exp0(rd, stems, ri):
    import torch
    import train_curve as tc
    model = tc.build_model(ri["args"]["layout"], ri["args"]["seed"])
    model.load_state_dict(torch.load(rd / "final.pth", map_location=tc.device)); model.eval()
    out = {}
    for a in ALPHAS:
        preds, curves = {}, {}
        for st in range(0, len(stems), 8):
            ss = stems[st:st + 8]
            img = torch.from_numpy(np.stack([load_img(EDITED / akey(a) / f"{s}.png") for s in ss]))[:, None].to(tc.device)
            with torch.no_grad(), torch.autocast(device_type=tc.device.type, dtype=torch.bfloat16, enabled=(tc.device.type == "cuda")):
                o, _ = model(img)
            for s, oo in zip(ss, o):
                preds[s], curves[s] = tc.decode(oo)
        out[a] = (preds, curves)
    return out


def infer_exp1(rd, stems, ri):
    import torch
    import train_basic as tb
    A = ri["args"]
    tb.configure_input_size(A.get("input_size", 224)); tb.configure_det_stride(A["det_stride"]); tb.configure_hm_sigma(A.get("hm_sigma"))
    tb.configure_attn_stride(1 if (A["attn_head"] == "unet" and A["mode"] == "abs") else 4)
    model = tb.build_model(A["mode"] == "abs", A["fuse"], A["seed"], oracle=False, det_stride=A["det_stride"], attn_arch=A["attn_head"])
    model.load_state_dict(torch.load(rd / "final.pth", map_location=tb.device)); model.eval()
    out = {}
    with torch.no_grad():
        for a in ALPHAS:
            preds = {}
            for s in stems:
                img = torch.from_numpy(load_img(EDITED / akey(a) / f"{s}.png"))[None, None]
                preds[s], _ = tb.predict(model, img, {"scale": (1.0, 1.0)}, A["pred_thresh"], A["pred_max_det"])
            out[a] = (preds, None)
    return out


def cmd_infer(args):
    info = json.load(open(EDITED / "info.json"))
    by_fold = {}
    for stem, t in info["targets"].items():
        by_fold.setdefault(t["fold"], []).append(stem)
    for arm in args.arms:
        for rd in sorted((MODELS / arm).glob("f*_seed*")):
            if not (rd / "final.pth").exists() or (rd / "bench" / f"preds_{akey(ALPHAS[-1])}.json").exists():
                continue
            ri = json.load(open(rd / "run_info.json"))
            fold = int(rd.name.split("_")[0][1:])
            stems = sorted(by_fold[fold])
            out = (infer_exp0 if ARMS[arm] == "exp0" else infer_exp1)(rd, stems, ri)
            (rd / "bench").mkdir(exist_ok=True)
            for a, (p, c) in out.items():
                json.dump(p, open(rd / "bench" / f"preds_{akey(a)}.json", "w"))
                if c is not None:
                    json.dump(c, open(rd / "bench" / f"curves_{akey(a)}.json", "w"))
            # α = 1 与训练时导出的预测比对
            ref = json.load(open(rd / "preds_test.json"))
            diff = max((abs(x - y) for s in stems for b1, b2 in zip(ref.get(s, []), out[1.0][0].get(s, [])) for x, y in zip(b1, b2)), default=0.0)
            nmis = sum(len(ref.get(s, [])) != len(out[1.0][0].get(s, [])) for s in stems)
            print(f"{arm}/{rd.name}: α=1 与 preds_test.json 最大差 {diff:.2e}，检测数不同的图 {nmis}", flush=True)


# ───────────────────────── eval ─────────────────────────
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def clip(b):
    return [min(max(b[0], 0), 224), min(max(b[1], 0), 224), min(max(b[2], 0), 224), min(max(b[3], 0), 224), *b[4:]]


def band_gt(gt_item, with_vis=False):
    """有 band 参数的 GT 框（与 band 曲线推出的框 IoU > 0.95 的那些）；其余（无参数）不计入 recall。
    with_vis：返回 [(框, 标注的 visibility)]。"""
    objs = se.band_objects(gt_item)
    import train_curve as tc
    cb = [tc.curve_box(o["x_vertex"], o["y_vertex"], o["slope"], o["span"] / 2, o["thickness"]) for o in objs]
    keep = []
    for g in gt_item["boxes"]:
        hits = [o for o, c in zip(objs, cb) if c is not None and iou(c, g) > 0.95]
        if hits:
            keep.append((g, hits[0].get("visibility")) if with_vis else g)
    return keep


def empty_positions(bgt, allgt):
    """机会水平对照：band GT 框水平平移到本图空白处（与所有 GT 的 IoU < 0.05，平移后 ≥ 80% 在图内）。"""
    out = {}
    for key, gs in bgt.items():
        pos = []
        for g in gs:
            for d in (70, -70, 110, -110, 40, -40):
                h = [g[0] + d, g[1], g[2] + d, g[3]]
                vis = (min(h[2], 224) - max(h[0], 0)) / max(g[2] - g[0], 1e-6)
                if vis >= 0.8 and all(iou(h, x) < 0.05 for x in allgt[key]):
                    pos.append([max(h[0], 0), h[1], min(h[2], 224), h[3]]); break
        out[key] = pos
    return out


def match(preds, gts, thr, k=None, conf=None):
    """greedy：分数降序，每个预测配最大 IoU 的未配 GT。返回 (命中的 GT 数, 未配上的预测数)。"""
    pr = sorted([clip(p) for p in preds if conf is None or p[4] >= conf], key=lambda p: -p[4])
    if k is not None:
        pr = pr[:k]
    used = [False] * len(gts); hit = fp = 0
    for p in pr:
        bi, bj = 0.0, -1
        for j, g in enumerate(gts):
            if not used[j]:
                v = iou(p, g)
                if v > bi:
                    bi, bj = v, j
        if bi >= thr:
            used[bj] = True; hit += 1
        else:
            fp += 1
    return hit, fp


def cmd_eval(args):
    import evaluate as ev
    DS = REV / "shared" / "datasets"
    gt = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}
    bvis = {(f, s): band_gt(gt[f]["test"][s], with_vis=True) for f in range(5) for s in gt[f]["test"]}
    bgt = {k: [g for g, _ in v] for k, v in bvis.items()}
    allgt = {(f, s): gt[f]["test"][s]["boxes"] for f in range(5) for s in gt[f]["test"]}
    empty = empty_positions(bgt, allgt)
    n_band = sum(len(v) for v in bgt.values()); n_empty = sum(len(v) for v in empty.values())
    VIS = ["clear", "medium", "weak"]
    vgt = {v: {k: [g for g, vv in lst if vv == v] for k, lst in bvis.items()} for v in VIS}
    n_vis = {v: sum(len(x) for x in vgt[v].values()) for v in VIS}
    KS = [1, 2, 3]
    res = {}   # (arm, metric, α) -> [per seed]
    for arm in args.arms:
        seeds = sorted({int(p.name.split("seed")[1]) for p in (MODELS / arm).glob("f*_seed*") if (p / "bench" / f"preds_{akey(0.0)}.json").exists()})
        for s in seeds:
            rds = {f: MODELS / arm / f"f{f}_seed{s}" for f in range(5)}
            if not all((rds[f] / "bench" / f"preds_{akey(0.0)}.json").exists() for f in range(5)):
                continue
            # 干净验证集选阈值（5 折合并，与主表同口径）
            sv, tv, nv = [], [], 0
            for f in range(5):
                a_, b_, n_ = ev.collect(json.load(open(rds[f] / "preds_val.json")), gt[f]["val"]); sv.append(a_); tv.append(b_); nv += n_
            conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
            for a in ALPHAS:
                P = {}
                for f in range(5):
                    for st, v in json.load(open(rds[f] / "bench" / f"preds_{akey(a)}.json")).items():
                        P[(f, st)] = v
                for thr in (0.3, 0.5):
                    for k in KS:
                        h = sum(match(P.get(key, []), g, thr, k=k)[0] for key, g in bgt.items())
                        res.setdefault((arm, f"R@{k} IoU{thr}", a), []).append(h / n_band)
                    h = sum(match(P.get(key, []), g, thr, conf=conf)[0] for key, g in bgt.items())
                    res.setdefault((arm, f"R@thr IoU{thr}", a), []).append(h / n_band)
                # FP/图、F1（对全部 GT 匹配，IoU 0.5，干净验证集阈值）
                hm = [match(P.get(key, []), g, 0.5, conf=conf) for key, g in allgt.items()]
                tp, fp = sum(h[0] for h in hm), sum(h[1] for h in hm)
                n_all = sum(len(g) for g in allgt.values())
                pp, rr = tp / max(tp + fp, 1), tp / n_all
                res.setdefault((arm, "FP/图", a), []).append(fp / len(allgt))
                res.setdefault((arm, "F1@thr IoU0.5（全部 GT）", a), []).append(2 * pp * rr / max(pp + rr, 1e-9))
                # 按标注的 visibility 分层（α = 1 时就是真实的 clear / medium / weak）
                for v in VIS:
                    res.setdefault((arm, f"R@2 IoU0.3 [{v}]", a), []).append(sum(match(P.get(key, []), g, 0.3, k=2)[0] for key, g in vgt[v].items()) / n_vis[v])
                    res.setdefault((arm, f"R@thr IoU0.3 [{v}]", a), []).append(sum(match(P.get(key, []), g, 0.3, conf=conf)[0] for key, g in vgt[v].items()) / n_vis[v])
                # 机会水平对照：空白处被前 3 个检测框到的比例
                res.setdefault((arm, "空位置 R@3 IoU0.3", a), []).append(sum(match(P.get(key, []), g, 0.3, k=3)[0] for key, g in empty.items()) / n_empty)
    arms = [a for a in args.arms if any(k[0] == a for k in res)]
    nseed = {a: len(res[(a, "R@1 IoU0.3", 1.0)]) for a in arms}

    def m(arm, met, a):
        return float(np.mean(res[(arm, met, a)]))

    L = [f"# 信号编辑 benchmark（{', '.join(f'{LABEL[a]} {nseed[a]} seeds' for a in arms)}；5 折合并 131 张、{n_band} 个 band 目标）", "",
         f"编辑：所有 band 目标按同一 α 缩放回波（tail_k = {EDIT['tail_k']}、厚度 × {EDIT['thick']}、{EDIT['noise']} 噪声补偿）。"
         "对比度标定：α ≈ 0.5–0.6 对应真实 weak 目标的下四分位，α = 0.25 降到背景水平（calib_tail1_thick1.25_gauss.md）。", ""]
    for met in ["R@2 IoU0.3", "R@thr IoU0.3", "R@1 IoU0.3", "R@3 IoU0.3", "R@2 IoU0.5", "R@thr IoU0.5", "FP/图", "F1@thr IoU0.5（全部 GT）"]:
        L += [f"## {met}", "", "| 方法 | " + " | ".join(f"α={a:g}" for a in ALPHAS) + " |", "|---|" + "---|" * len(ALPHAS)]
        for arm in arms:
            L.append(f"| {LABEL[arm]} | " + " | ".join(f"{m(arm, met, a):.3f}" for a in ALPHAS) + " |")
        L.append("")
    L += [f"## 真实目标按标注的 visibility 分层（α = 1，未编辑；n = {', '.join(f'{v} {n_vis[v]}' for v in VIS)}）", "",
          "| 方法 | " + " | ".join(f"R@2 [{v}]" for v in VIS) + " | " + " | ".join(f"R@thr [{v}]" for v in VIS) + " |",
          "|---|" + "---|" * (2 * len(VIS))]
    for arm in arms:
        L.append(f"| {LABEL[arm]} | " + " | ".join(f"{m(arm, f'R@2 IoU0.3 [{v}]', 1.0):.3f}" for v in VIS) + " | " +
                 " | ".join(f"{m(arm, f'R@thr IoU0.3 [{v}]', 1.0):.3f}" for v in VIS) + " |")
    L.append("")
    # 配对
    def pr(x, y):
        d = np.array(y) - np.array(x)
        if len(d) < 2:
            return f"{d.mean():+.3f}"
        rng = np.random.default_rng(0); bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] {int((d > 0).sum())}/{int((d == 0).sum())}/{int((d < 0).sum())}"
    for met in ["R@2 IoU0.3", "R@thr IoU0.3", "F1@thr IoU0.5（全部 GT）", "FP/图"]:
        L += [f"## 配对 Δ {met}（同 seed）", "", "| A → B | " + " | ".join(f"α={a:g}" for a in ALPHAS[:-1]) + " |", "|---|" + "---|" * (len(ALPHAS) - 1)]
        for a_, b_ in PAIRS:
            if a_ in arms and b_ in arms:
                n = min(nseed[a_], nseed[b_])
                L.append(f"| {LABEL[a_]} → {LABEL[b_]} | " + " | ".join(pr(res[(a_, met, a)][:n], res[(b_, met, a)][:n]) for a in ALPHAS[:-1]) + " |")
        L.append("")
    L += ["## 配对 Δ：真实 weak 目标（α = 1，未编辑）", "", "| A → B | R@2 IoU0.3 [weak] | R@thr IoU0.3 [weak] |", "|---|---|---|"]
    for a_, b_ in PAIRS:
        if a_ in arms and b_ in arms:
            n = min(nseed[a_], nseed[b_])
            L.append(f"| {LABEL[a_]} → {LABEL[b_]} | " + " | ".join(pr(res[(a_, met, 1.0)][:n], res[(b_, met, 1.0)][:n]) for met in ("R@2 IoU0.3 [weak]", "R@thr IoU0.3 [weak]")) + " |")
    L.append("")
    L += [f"## α = 0：目标被抹掉后，原位置仍被检出的比例（靠上下文\"脑补\"；对照 = 同样大小的框放到本图空白处，{n_empty} 个）", "",
          "| 方法 | R@thr IoU0.3 | R@3 IoU0.3：原位置 | R@3 IoU0.3：空白处（机会水平） | 超出机会水平 |", "|---|---|---|---|---|"]
    for arm in arms:
        r3, e3 = m(arm, "R@3 IoU0.3", 0.0), m(arm, "空位置 R@3 IoU0.3", 0.0)
        L.append(f"| {LABEL[arm]} | {m(arm, 'R@thr IoU0.3', 0.0):.3f} | {r3:.3f} | {e3:.3f} | {r3 - e3:+.3f} |")
    txt = "\n".join(L)
    print(txt)
    (HERE / "results" / "bench.md").write_text(txt + "\n", encoding="utf-8")
    json.dump({f"{k[0]}|{k[1]}|{k[2]:g}": v for k, v in res.items()}, open(HERE / "results" / "bench.json", "w"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    for c in ("infer", "eval"):
        p = sub.add_parser(c); p.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()
    {"build": cmd_build, "infer": cmd_infer, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
