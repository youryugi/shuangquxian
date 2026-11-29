"""收集要人工审核的高分背景误检：curve_local / curve_hough × 10 seeds 的测试集预测，
分数 ≥ 该 seed 合并验证集选的阈值、与所有 GT 框 IoU < 0.1。同一图上位置相近的（框 IoU ≥ 0.3 或顶点距离 ≤ 12 px）合并成一项，
记录有多少个 run 在这里出过高分误检。输出 JSON（审核页面的数据）。

    python collect_bgfp.py OUT.json [--exps curve_local curve_hough] [--include-iou01-03]
"""
import argparse, base64, io, json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent; REV = HERE.parent
sys.path.insert(0, str(REV / "shared")); sys.path.insert(0, str(REV / "exp1_basic")); sys.path.insert(0, str(HERE))
from evaluate import box_iou, clip_box, collect, select_conf  # noqa
import train_curve as tc  # noqa

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--exps", nargs="+", default=["curve_local", "curve_hough"])
args = ap.parse_args()
DS = REV / "shared" / "datasets"
gt = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}
dst = {f: tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "test") for f in range(5)}
cands = {}   # (f, stem) -> list
nrun = 0
for e in args.exps:
    for s in range(10):
        nrun += 1
        sv, tv, nv = [], [], 0
        for f in range(5):
            a, b, n = collect(json.load(open(HERE / "runs/ds2" / e / f"f{f}_seed{s}/preds_val.json")), gt[f]["val"]); sv.append(a); tv.append(b); nv += n
        conf, _ = select_conf(np.concatenate(sv), np.concatenate(tv), nv)
        for f in range(5):
            rd = HERE / "runs/ds2" / e / f"f{f}_seed{s}"
            B = json.load(open(rd / "preds_test.json")); C = json.load(open(rd / "curves_test.json"))
            for stem in dst[f].stems:
                for b, c in zip(B.get(stem, []), C.get(stem, [])):
                    if b[4] < conf:
                        continue
                    cb = clip_box(b[:4], 224, 224)
                    if max([box_iou(cb, g) for g in gt[f]["test"][stem]["boxes"]] or [0.0]) < 0.1:
                        cands.setdefault((f, stem), []).append(dict(box=cb[:4], curve=c[:5], score=b[4], run=f"{e}/s{s}"))
items = []
for (f, stem), cs in cands.items():
    cs.sort(key=lambda d: -d["score"])
    clusters = []
    for d in cs:
        for cl in clusters:
            r = cl[0]
            if box_iou(d["box"], r["box"]) >= 0.3 or math.hypot(d["curve"][0] - r["curve"][0], d["curve"][1] - r["curve"][1]) <= 12:
                cl.append(d); break
        else:
            clusters.append([d])
    for cl in clusters:
        r = cl[0]
        items.append(dict(fold=f, stem=stem, box=[round(v, 1) for v in r["box"]], curve=[round(v, 2) for v in r["curve"]],
                          max_score=round(r["score"], 3), n_runs=len({d["run"] for d in cl}),
                          runs_by_exp={e: len({d["run"] for d in cl if d["run"].startswith(e + "/")}) for e in args.exps}))
items.sort(key=lambda d: (-d["n_runs"], -d["max_score"]))
imgs = {}
for it in items:
    k = it["stem"]
    if k not in imgs:
        buf = io.BytesIO(); Image.open(dst[it["fold"]].files[k]).convert("L").save(buf, "PNG")
        imgs[k] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
gts = {it["stem"]: [[round(v, 1) for v in g[:4]] for g in gt[it["fold"]]["test"][it["stem"]]["boxes"]] for it in items}
gtc = {}
for it in items:
    if it["stem"] not in gtc:
        gtc[it["stem"]] = [[round(c["xv"], 2), round(c["yv"], 2), round(c["s"], 3), round(c["w"], 2)] for c in dst[it["fold"]].params[it["stem"]]]
for i, it in enumerate(items):
    it["id"] = f"{it['stem']}_{i:03d}"
json.dump(dict(n_runs=nrun, exps=args.exps, items=items, images=imgs, gt_boxes=gts, gt_curves=gtc), open(args.out, "w"))
hist = np.bincount([it["n_runs"] for it in items])
print("items", len(items), "images", len(imgs), "n_runs 分布:", {i: int(v) for i, v in enumerate(hist) if v})
print("png 总大小 KB", sum(len(v) for v in imgs.values()) // 1024)
