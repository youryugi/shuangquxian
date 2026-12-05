"""找两个数据集里可能漏标的双曲线（只出候选，人看图决定补不补）。

三种证据，各自独立：
  A. 检测器共识：实验 12（v2 划分）每张图都被 5 折里没见过它的模型预测过，7 个结构 × 10 seeds = 70 个 run。
     每个 run 只取 >= 它自己验证集选出的置信度阈值的框；与该图任何标注框（HBAT 框 ∪ 官方框）IoU < 0.1
     且中心不落在任何标注框里的，算"没对上"。跨 run 聚类（IoU >= 0.3），被 >= SUPPORT 比例的 run 同时报出的
     位置列为候选。
  B. 官方框里没有 HBAT 带：官方框被 HBAT 框覆盖的面积比例 < 0.3，且没有任何 HBAT 框的中心落在里面。
  C. （只数据集 2）官方增强图是逐张单独手标的：aug_1（加噪，位置不变）、aug_2（平移，用互相关估计位移）、
     aug_4（水平翻转）换回原图坐标后，与 HBAT 框和 aug_6 官方框都对不上的框。

输出（--out，默认 data/missing_label_audit/）：
  candidates_ds{1,2}.json   每张图的候选
  ds{1,2}/<item>.png        叠图：绿 = HBAT 框，蓝虚线 = 官方框，红 = 候选 A（数字 = 支持率），
                            橙 = 候选 B，紫 = 候选 C
  index.html                所有候选图一页看完
用法（gpr 环境，仓库根目录）：
    python tools/annotation/find_missing.py
"""
import argparse
import glob
import html
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
MIRROR = Path.home() / "split_v2_mirror/experiments/revision"
RUNS = MIRROR / "exp12_split_v2/runs"
DS = MIRROR / "shared/datasets"
ARMS = ["off_none", "off_band", "off_boxmask", "nl_none", "nl_band", "bias_band", "bias_boxmask"]
PREFIX = {"ds1": "d1_s224_", "ds2": "c_"}
AUG_DIR = REPO / "data/additional_utilities/original/augmented_utilities"


def iou_mat(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def covered_frac(box, others, w, h):
    """Fraction of box area covered by the union of others (raster)."""
    m = np.zeros((h, w), bool)
    for o in others:
        x1, y1, x2, y2 = [int(round(v)) for v in o]
        m[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)] = True
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = max(x1, 0), max(y1, 0)
    sub = m[y1:y2, x1:x2]
    return float(sub.mean()) if sub.size else 1.0


def load_items(ds):
    items, fold_of = {}, {}
    for f in range(5):
        gt = json.load(open(DS / f"{ds}_f{f}_s100_hbatbox/gt_boxes.json"))
        for key, r in gt["test"].items():
            r = dict(r, image=str(DS / f"{ds}_f{f}_s100_hbatbox/images/test/{key}.jpg"))
            items[key] = r
            fold_of[key] = f
    return items, fold_of


def evidence_a(ds, items, fold_of, support):
    out = {k: [] for k in items}
    runs_per_fold = {}
    for f in range(5):
        runs = []
        for arm in ARMS:
            for sd in sorted(glob.glob(str(RUNS / ds / f"{PREFIX[ds]}{arm}" / f"f{f}_seed*"))):
                p = Path(sd) / "preds_test.json"
                if not p.exists():
                    continue
                conf = json.load(open(Path(sd) / "metrics.json"))["val"]["selected_conf"]
                runs.append((json.load(open(p)), conf))
        runs_per_fold[f] = runs
    for key, r in items.items():
        runs = runs_per_fold[fold_of[key]]
        w, h = r["width"], r["height"]
        gtb = np.array(r["boxes_hbat"] + r["boxes_official"], float).reshape(-1, 4)
        pool = []  # (box, score, run_idx)
        for ri, (preds, conf) in enumerate(runs):
            for b in preds.get(key, []):
                if b[4] < conf:
                    continue
                bb = np.clip(np.array(b[:4], float), [0, 0, 0, 0], [w, h, w, h])
                if (bb[2] - bb[0]) < 4 or (bb[3] - bb[1]) < 4:
                    continue
                cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                inside = ((gtb[:, 0] <= cx) & (cx <= gtb[:, 2]) & (gtb[:, 1] <= cy) & (cy <= gtb[:, 3])).any() if len(gtb) else False
                if inside or (len(gtb) and iou_mat(bb, gtb).max() >= 0.1):
                    continue
                pool.append((bb, float(b[4]), ri))
        pool.sort(key=lambda t: -t[1])
        used = [False] * len(pool)
        for i, (bb, s, ri) in enumerate(pool):
            if used[i]:
                continue
            members = [j for j in range(i, len(pool)) if not used[j] and iou_mat(bb, pool[j][0])[0, 0] >= 0.3]
            for j in members:
                used[j] = True
            run_ids = {pool[j][2] for j in members}
            frac = len(run_ids) / max(len(runs), 1)
            if frac >= support:
                med = np.median([pool[j][0] for j in members], axis=0)
                out[key].append({"box": [round(float(v), 1) for v in med], "support": round(frac, 2),
                                 "mean_score": round(float(np.mean([pool[j][1] for j in members])), 3)})
    return out, {f: len(v) for f, v in runs_per_fold.items()}


def evidence_b(items):
    out = {}
    for key, r in items.items():
        w, h = r["width"], r["height"]
        c = []
        for ob in r["boxes_official"]:
            fr = covered_frac(ob, r["boxes_hbat"], w, h)
            hb = np.array(r["boxes_hbat"], float).reshape(-1, 4)
            cx, cy = (hb[:, 0] + hb[:, 2]) / 2, (hb[:, 1] + hb[:, 3]) / 2
            has_center = ((ob[0] <= cx) & (cx <= ob[2]) & (ob[1] <= cy) & (cy <= ob[3])).any()
            if fr < 0.3 and not has_center:
                c.append({"box": [round(v, 1) for v in ob], "covered_by_hbat": round(fr, 2)})
        out[key] = c
    return out


def yolo_boxes(path, w, h):
    if not path.exists():
        return []
    bs = []
    for ln in open(path):
        p = ln.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = [float(v) for v in p[1:5]]
        bs.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return bs


def estimate_shift(a, b, maxs=40):
    """Integer (dx, dy) such that b[y, x] ~ a[y - dy, x - dx]."""
    a = a - a.mean(); b = b - b.mean()
    best, arg = -1e9, (0, 0)
    H, W = a.shape
    for dy in range(-maxs, maxs + 1, 1):
        for dx in range(-maxs, maxs + 1, 1):
            ya, yb = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
            xa, xb = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
            pa, pb = a[ya, xa], b[yb, xb]
            if pa.size < 0.5 * a.size:
                continue
            v = (pa * pb).sum() / (np.sqrt((pa ** 2).sum() * (pb ** 2).sum()) + 1e-9)
            if v > best:
                best, arg = v, (dx, dy)
    return arg, best


def evidence_c(items):
    out = {}
    for key, r in items.items():
        item, w, h = r["item"], r["width"], r["height"]
        ref = r["boxes_hbat"] + r["boxes_official"]
        c = []
        orig = np.asarray(Image.open(r["image"]).convert("L").resize((w, h)), float)
        for k in (1, 2, 4):
            bs = yolo_boxes(AUG_DIR / "annotations/YOLO_format" / f"{item}_aug_{k}.txt", w, h)
            if not bs:
                continue
            if k == 4:
                bs = [[w - b[2], b[1], w - b[0], b[3]] for b in bs]
            if k == 2:
                img = np.asarray(Image.open(AUG_DIR / f"{item}_aug_2.jpg").convert("L").resize((w, h)), float)
                (dx, dy), corr = estimate_shift(orig[::2, ::2], img[::2, ::2], 20)
                dx, dy = 2 * dx, 2 * dy
                if corr < 0.6:
                    continue
                bs = [[b[0] - dx, b[1] - dy, b[2] - dx, b[3] - dy] for b in bs]
            for b in bs:
                b = list(np.clip(b, 0, [w, h, w, h]))
                if (b[2] - b[0]) < 4 or (b[3] - b[1]) < 4:
                    continue
                if covered_frac(b, ref, w, h) < 0.3:
                    c.append({"box": [round(float(v), 1) for v in b], "aug": k})
        # merge the same target reported by several aug versions
        merged = []
        for cc in c:
            for m in merged:
                if iou_mat(cc["box"], m["box"])[0, 0] >= 0.3:
                    m["augs"].append(cc["aug"]); break
            else:
                merged.append({"box": cc["box"], "augs": [cc["aug"]]})
        out[key] = merged
    return out


def draw(r, a, b, c, path, scale):
    img = Image.open(r["image"]).convert("RGB").resize((r["width"], r["height"]))
    img = img.resize((int(r["width"] * scale), int(r["height"] * scale)))
    d = ImageDraw.Draw(img)
    S = lambda bx: [v * scale for v in bx]
    for bx in r["boxes_official"]:
        x1, y1, x2, y2 = S(bx)
        for x in np.arange(x1, x2, 8):
            d.line([x, y1, min(x + 4, x2), y1], fill=(60, 120, 255), width=2)
            d.line([x, y2, min(x + 4, x2), y2], fill=(60, 120, 255), width=2)
        for y in np.arange(y1, y2, 8):
            d.line([x1, y, x1, min(y + 4, y2)], fill=(60, 120, 255), width=2)
            d.line([x2, y, x2, min(y + 4, y2)], fill=(60, 120, 255), width=2)
    for bx in r["boxes_hbat"]:
        d.rectangle(S(bx), outline=(0, 220, 0), width=2)
    for i, e in enumerate(a):
        d.rectangle(S(e["box"]), outline=(255, 0, 0), width=3)
        d.text((S(e["box"])[0] + 3, S(e["box"])[1] + 2), f"A{i+1} {int(e['support']*100)}%", fill=(255, 0, 0))
    for i, e in enumerate(b):
        d.rectangle(S(e["box"]), outline=(255, 150, 0), width=3)
        d.text((S(e["box"])[0] + 3, S(e["box"])[3] - 12), f"B{i+1}", fill=(255, 150, 0))
    for i, e in enumerate(c):
        d.rectangle(S(e["box"]), outline=(200, 0, 255), width=3)
        d.text((S(e["box"])[0] + 3, S(e["box"])[1] + 12), f"C{i+1} aug{''.join(map(str, e['augs']))}", fill=(200, 0, 255))
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/missing_label_audit"))
    ap.add_argument("--support", type=float, default=0.3)
    args = ap.parse_args()
    out = Path(args.out)
    rows = []
    summary = {}
    for ds in ("ds1", "ds2"):
        items, fold_of = load_items(ds)
        a, nruns = evidence_a(ds, items, fold_of, args.support)
        b = evidence_b(items)
        c = evidence_c(items) if ds == "ds2" else {k: [] for k in items}
        (out / ds).mkdir(parents=True, exist_ok=True)
        res = {}
        for key, r in sorted(items.items(), key=lambda t: t[1]["item"]):
            if not (a[key] or b[key] or c[key]):
                continue
            res[key] = {"item": r["item"], "file": r["file"], "hbat_image": os.path.basename(r["file"]), "category": r.get("category"),
                        "n_hbat": len(r["boxes_hbat"]), "n_official": len(r["boxes_official"]),
                        "A_detector": a[key], "B_official_no_band": b[key], "C_other_aug": c[key]}
            png = out / ds / f"{r['item']}.png"
            draw(r, a[key], b[key], c[key], png, 1.0 if r["width"] >= 600 else 3.0)
            score = max([e["support"] for e in a[key]] + [0]) + len(b[key]) + 0.5 * len(c[key])
            rows.append((ds, r["item"], png.relative_to(out), res[key], score))
        json.dump({"runs_per_fold": nruns, "support_threshold": args.support, "images": res},
                  open(out / f"candidates_{ds}.json", "w"), indent=1, ensure_ascii=False)
        summary[ds] = {"n_images": len(items), "n_flagged": len(res),
                       "A": sum(len(v) for v in a.values()), "B": sum(len(v) for v in b.values()),
                       "C": sum(len(v) for v in c.values()), "runs_per_fold": nruns}
    print(json.dumps(summary, indent=1))
    h = ["<html><meta charset='utf-8'><title>漏标候选</title><body style='font-family:sans-serif'>",
         "<h2>漏标候选</h2><p>绿 = HBAT 框；蓝虚线 = 官方框；红 A = 检测器共识（%=报出它的 run 比例）；"
         "橙 B = 官方框里没有 HBAT 带；紫 C = 其他官方增强图标了、这张没标（数据集 2）。</p>",
         f"<pre>{html.escape(json.dumps(summary, ensure_ascii=False))}</pre>"]
    for ds in ("ds1", "ds2"):
        h.append(f"<h2>{ds}</h2>")
        for _, item, png, rec, sc in sorted([t for t in rows if t[0] == ds], key=lambda t: -t[4]):
            txt = (f"{item} ({rec['category'] or ''}) HBAT {rec['n_hbat']} / 官方 {rec['n_official']} — "
                   f"A {len(rec['A_detector'])}, B {len(rec['B_official_no_band'])}, C {len(rec['C_other_aug'])}<br>"
                   f"<small>{html.escape(os.path.basename(rec['file']))}</small>")
            h.append(f"<div style='display:inline-block;margin:6px;vertical-align:top'><img src='{png}' width=480><br>{txt}</div>")
    h.append("</body></html>")
    (out / "index.html").write_text("\n".join(h), encoding="utf-8")


if __name__ == "__main__":
    main()
