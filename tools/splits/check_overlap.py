"""划分泄露的补充核查：部分重叠的截图（2026-11-30）。

make_splits.py 用半幅模板匹配（128 px）算相似度、按 0.75 分组。数据集 1 的 line 系列是同一条长测线上截取的不同窗口，
两张图可能只有 20–50% 的区域相同、而且上下错开几百像素，半幅模板匹配抓不到（相似度只有 0.07–0.12）。

这里对每一对**不同来源组**的原图，用 tools/annotation/d1_duplicates.py 的做法：ORB 估计相似变换 → 对齐 → 去噪带通 →
重叠区里 64×64 小块的相关系数中位数（至少 5 块）。中位数 >= THRESH 记为"有相同内容"。

    python tools/splits/check_overlap.py            # → data/splits/overlap_audit.md、overlap_audit.json、overlap_pairs_<ds>.png
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "tools", "annotation"))
import d1_duplicates as dd  # noqa: E402

THRESH = 0.6
SPLITS = {"ds1": "data/splits/dataset1_roboflow.json", "ds2": "data/splits/dataset2_mendeley.json"}
_SPLIT, _IMG = {}, {}


def img(ds, k):
    """数据集 2 的原图只有 224×224，重叠区凑不够 5 个 64×64 小块（tile_median 恒为 0），先放大到 640。"""
    if (ds, k) not in _IMG:
        x = dd._load(R, _SPLIT[ds]["items"][k])
        if max(x.shape) < 400:
            x = cv2.resize(x, (640, 640), interpolation=cv2.INTER_CUBIC)
        _IMG[(ds, k)] = x
    return _IMG[(ds, k)]


def compare(job):
    ds, a, b = job
    A, B = img(ds, a), img(ds, b)
    M, n = dd.estimate_transform(A, B)
    if M is None:
        return a, b, 0.0, 0, 0.0, n
    med, nt = dd.tile_median(A, B, M)
    ov = float((cv2.warpAffine(np.ones(A.shape, np.float32), M, B.shape[::-1]) > 0.99).mean())
    return a, b, med, nt, ov, n


def sheet(ds, rows, path):
    tiles = []
    for a, b, med, *_ in rows[:12]:
        A, B = img(ds, a), img(ds, b)
        M, _ = dd.estimate_transform(A, B)
        Aw = cv2.warpAffine(A, M, B.shape[::-1])
        valid = cv2.warpAffine(np.ones(A.shape, np.uint8), M, B.shape[::-1]) > 0
        ys, xs = np.where(valid)
        pa, pb = Aw[ys.min():ys.max(), xs.min():xs.max()], B[ys.min():ys.max(), xs.min():xs.max()]
        h = 200; w = max(1, int(pa.shape[1] * h / max(pa.shape[0], 1)))
        t = np.concatenate([cv2.resize(pa, (w, h)), np.full((h, 4), 255, np.uint8), cv2.resize(pb, (w, h))], 1)
        cv2.putText(t, f"{a} | {b} | {med:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 3)
        cv2.putText(t, f"{a} | {b} | {med:.2f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        tiles.append(t)
    if tiles:
        W = max(t.shape[1] for t in tiles)
        cv2.imwrite(path, np.concatenate([np.pad(t, ((0, 6), (0, W - t.shape[1])), constant_values=255) for t in tiles], 0))


def main():
    out, L = {}, ["# 划分泄露补充核查：部分重叠的截图（2026-11-30，tools/splits/check_overlap.py）", "",
                  f"对每一对不同来源组的原图：ORB 对齐后，重叠区 64×64 小块带通相关系数的中位数 >= {THRESH} 记为有相同内容。"
                  "参照：同组内确认的同一张图都在 0.90 以上；内容不同的图（含版面相同的钢筋排相邻测线）在 0.76 以下，跨组的无关图一般在 0.4 以下。", ""]
    for ds, sp in SPLITS.items():
        _SPLIT[ds] = json.load(open(os.path.join(R, sp), encoding="utf-8"))
        items = _SPLIT[ds]["items"]
        g_of = {k: v["group"] for k, v in items.items()}
        jobs = [(ds, a, b) for a, b in itertools.combinations(sorted(items), 2) if g_of[a] != g_of[b]]
        with Pool(30) as pool:
            res = pool.map(compare, jobs, chunksize=25)
        res.sort(key=lambda r: -r[2])
        flagged = [r for r in res if r[2] >= THRESH and r[3] >= 5]
        groups = _SPLIT[ds]["groups"]
        per_fold = []
        for f, fo in enumerate(_SPLIT[ds]["folds"]):
            te = {i for g in fo["test"] for i in groups[g]}
            other = {i for g in fo["val"] + fo["train_pool"] for i in groups[g]}
            hit = sorted({a for a, b, *_ in flagged if a in te and b in other} | {b for a, b, *_ in flagged if b in te and a in other})
            per_fold.append({"fold": f, "test_items": len(te), "test_items_with_overlap": hit})
        out[ds] = {"pairs_compared": len(res), "flagged": [dict(a=a, b=b, tile_median=round(m, 3), tiles=nt, overlap=round(ov, 2), inliers=n,
                                                                group_a=g_of[a], group_b=g_of[b]) for a, b, m, nt, ov, n in flagged],
                   "per_fold": per_fold, "next_below": [dict(a=a, b=b, tile_median=round(m, 3)) for a, b, m, *_ in res[len(flagged):len(flagged) + 5]]}
        L += [f"## {ds}（{len(items)} 个原图，跨组对 {len(res)} 对）", "", f"有相同内容的跨组对：**{len(flagged)}** 对。", "",
              "| 原图 A | 原图 B | 小块相关中位数 | 重叠占图像 | 组 A / 组 B |", "|---|---|---|---|---|"]
        L += [f"| {a} | {b} | {m:.3f} | {ov:.2f} | {g_of[a]} / {g_of[b]} |" for a, b, m, nt, ov, n in flagged]
        L += ["", "阈值以下最高的 5 对：" + "，".join(f"{a} / {b} {m:.3f}" for a, b, m, *_ in res[len(flagged):len(flagged) + 5]), "",
              "| 折 | 测试原图 | 其中与训练 / 验证图有相同内容的 | 原图名 |", "|---|---|---|---|"]
        L += [f"| {p['fold']} | {p['test_items']} | {len(p['test_items_with_overlap'])} | {', '.join(p['test_items_with_overlap'])} |" for p in per_fold]
        L.append("")
        sheet(ds, flagged, os.path.join(R, "data", "splits", f"overlap_pairs_{ds}.png"))
    json.dump(out, open(os.path.join(R, "data", "splits", "overlap_audit.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    txt = "\n".join(L)
    open(os.path.join(R, "data", "splits", "overlap_audit.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
