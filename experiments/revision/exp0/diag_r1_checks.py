"""exp0 补充检查（只读 run 产物）：
1. 复现 r1.json 的 pooled test F1（确认重建的 GT 一致）
2. test 上最优阈值 F1（oracle）——把"阈值选择噪声"和"排序能力"分开
3. 曲线误差在两个 arm 都命中的同一批 GT 上比（去掉命中集合不同的偏差）
4. slope 误差的常数预测下限
"""
import json, math, sys
from pathlib import Path
import numpy as np

REV = Path(__file__).resolve().parents[1]
DS = Path(sys.argv[1]) if len(sys.argv) > 1 else REV / "shared" / "datasets"
sys.path.insert(0, str(REV / "shared")); sys.path.insert(0, str(REV / "exp1_basic")); sys.path.insert(0, str(REV / "exp0"))
from evaluate import collect, select_conf, prf_at, ap50, f1_curve, box_iou, clip_box, CONF_GRID  # noqa
import train_curve as tc  # noqa

R1 = json.load(open(REV / "exp0/results/r1.json", encoding="utf-8"))["per_seed"]
CURVE = ["curve_local", "curve_hough", "curve_boxgrid", "curve_hough_boxpseudo"]
REF = ["hbatbox_flipfix_none", "hbatbox_flipfix_abs_fitbox", "hbatbox_flipfix_boxmask_bandbox_nms"]
root = {e: REV / "exp0/runs" for e in CURVE}; root.update({e: REV / "exp1_basic/runs_cv" for e in REF})
GT = {f: json.load(open(DS / f"ds2_f{f}_s100_hbatbox/gt_boxes.json", encoding="utf-8")) for f in range(5)}


def rd(e, f, s):
    return root[e] / "ds2" / e / f"f{f}_seed{s}"


def pooled(e, s):
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        a, b, n = collect(json.load(open(rd(e, f, s) / "preds_val.json")), GT[f]["val"]); sv.append(a); tv.append(b); nv += n
        a, b, n = collect(json.load(open(rd(e, f, s) / "preds_test.json")), GT[f]["test"]); st.append(a); tt.append(b); nt += n
    sv, tv, st, tt = map(np.concatenate, (sv, tv, st, tt))
    conf, _ = select_conf(sv, tv, nv)
    fc = f1_curve(st, tt, nt)
    i = int(np.argmax(fc))
    return dict(test_F1=prf_at(st, tt, nt, conf)["F1"], oracle_F1=float(fc[i]), val_conf=float(conf), oracle_conf=float(CONF_GRID[i]))


def pr(a, b):
    d = np.array(b) - np.array(a)
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return f"{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] {int((d > 0).sum())}/{int((d == 0).sum())}/{int((d < 0).sum())}"


res = {e: {s: pooled(e, s) for s in range(10)} for e in CURVE + REF}
print("## 1+2. pooled test F1 复现 / oracle F1")
print("| exp | test F1 (复现) | r1.json | oracle F1 | val 阈值 | oracle 阈值 |")
for e in CURVE + REF:
    g = lambda k: np.mean([res[e][s][k] for s in range(10)])
    ref = np.mean([R1[e][str(s)]["test_F1"] for s in range(10)])
    print(f"| {e} | {g('test_F1'):.3f} | {ref:.3f} | {g('oracle_F1'):.3f} | {g('val_conf'):.2f} | {g('oracle_conf'):.2f} |")
print("\n| A → B | Δ val-thr F1 | Δ oracle F1 |")
for a, b in [("curve_local", "curve_hough"), ("curve_boxgrid", "curve_hough"), ("curve_hough_boxpseudo", "curve_hough"),
             ("hbatbox_flipfix_none", "curve_local"), ("hbatbox_flipfix_boxmask_bandbox_nms", "curve_hough"),
             ("hbatbox_flipfix_boxmask_bandbox_nms", "curve_local"), ("hbatbox_flipfix_abs_fitbox", "curve_hough")]:
    print(f"| {a} → {b} | {pr([res[a][s]['test_F1'] for s in range(10)], [res[b][s]['test_F1'] for s in range(10)])} | "
          f"{pr([res[a][s]['oracle_F1'] for s in range(10)], [res[b][s]['oracle_F1'] for s in range(10)])} |")

# 3. 曲线误差：同一批 GT
dsets = {f: tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "test") for f in range(5)}


def hits(e, s, conf):
    out = {}
    for f in range(5):
        curves = json.load(open(rd(e, f, s) / "curves_test.json")); boxes = json.load(open(rd(e, f, s) / "preds_test.json"))
        ds = dsets[f]
        for stem in ds.stems:
            gts = ds.params[stem]
            gtb = [tc.curve_box(c["xv"], c["yv"], c["s"], c["w"], c["th"]) for c in gts]
            dets = sorted([(b, c) for b, c in zip(boxes.get(stem, []), curves.get(stem, [])) if b[4] >= conf], key=lambda d: -d[0][4])
            used = [False] * len(gts)
            for b, c in dets:
                bi, bj = 0.0, -1
                for j, g in enumerate(gtb):
                    if not used[j] and g is not None:
                        iou = box_iou(clip_box(b[:4], 224, 224), g)
                        if iou > bi:
                            bi, bj = iou, j
                if bi >= 0.5:
                    used[bj] = True
                    g = gts[bj]
                    if g["src"] == "band":
                        out[(f, stem, bj)] = (math.hypot(c[0] - g["xv"], c[1] - g["yv"]), abs(math.log(c[2] / g["s"])))
    return out


print("\n## 3. 曲线误差：只在 A、B 都命中的 GT 上（每 seed 取中位数，再对 seed 平均）")
H = {e: {s: hits(e, s, res[e][s]["val_conf"]) for s in range(10)} for e in CURVE}
for a, b in [("curve_local", "curve_hough"), ("curve_boxgrid", "curve_hough"), ("curve_hough_boxpseudo", "curve_hough")]:
    ra, rb, sa, sb, n = [], [], [], [], []
    for s in range(10):
        k = sorted(set(H[a][s]) & set(H[b][s])); n.append(len(k))
        ra.append(np.median([H[a][s][x][0] for x in k])); rb.append(np.median([H[b][s][x][0] for x in k]))
        sa.append(np.median([H[a][s][x][1] for x in k])); sb.append(np.median([H[b][s][x][1] for x in k]))
    print(f"{a} → {b}: n 共同命中≈{np.mean(n):.0f}; 顶点 {np.mean(ra):.2f} → {np.mean(rb):.2f} px ({pr(ra, rb)}); "
          f"slope {np.mean(sa):.3f} → {np.mean(sb):.3f} ({pr(sa, sb)})")

# 4. slope 常数预测下限
print("\n## 4. slope |log 比| 的参照")
tr = [c["s"] for f in range(5) for st in tc.CurveDataset(DS / f"ds2_f{f}_s100_hbatbox", "train").params.values() for c in st if c["src"] == "band"]
te = {(f, st): [c["s"] for c in cs if c["src"] == "band"] for f in range(5) for st, cs in dsets[f].params.items()}
allte = [x for v in te.values() for x in v]
med = float(np.exp(np.median(np.log(tr))))
print(f"训练集 slope 中位数 {med:.2f}; 用它当常数预测，测试集 |log 比| 中位数 = {np.median([abs(math.log(x / med)) for x in allte]):.3f}")
lo = [abs(math.log(x) - np.mean(np.log(v))) for v in te.values() if len(v) >= 2 for x in v]
print(f"同图 GT 平均 log slope 当预测（oracle，只算≥2 目标的图，n={len(lo)}）：中位数 {np.median(lo):.3f}")
# 两次标注一致性没有数据；只给分布
print(f"测试集 slope 分位数 10/50/90: {np.percentile(allte, [10, 50, 90]).round(2)}")
