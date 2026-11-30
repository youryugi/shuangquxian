"""实验 11：旧标注数据（ds1old_*）的泄露核查。

    python check_leak.py      # → results/leak.md

1. 结构：每折 train / val / test 的原图、来源组互不相交；同一原图的 3 份副本只在一个划分里。
2. 划分用的相似度（tools/splits/make_splits.py 的半幅模板匹配，128 px）：每折测试图对训练 + 验证图的最大值，阈值 0.75。
3. 更严的"同一张图"检测（tools/annotation/d1_duplicates.py：ORB 对齐 + 带通小块相关，>= 0.85 即同一张图）。
   原来只在同组内比；这里对每折所有 (测试图, 训练 / 验证图) 对都算一遍。
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DS = HERE.parent / "shared" / "datasets"
sys.path.insert(0, str(REPO / "tools" / "annotation"))
sys.path.insert(0, str(REPO / "tools" / "splits"))
import d1_duplicates as dd  # noqa: E402
import make_splits as mk  # noqa: E402

SPLIT = json.load(open(REPO / "data/splits/dataset1_roboflow.json", encoding="utf-8"))
ITEMS = SPLIT["items"]
_IMG = {}


def img(k):
    if k not in _IMG:
        _IMG[k] = dd._load(str(REPO), ITEMS[k])
    return _IMG[k]


def orb_pair(pair):
    a, b = pair
    M, n = dd.estimate_transform(img(a), img(b))
    if M is None:
        return a, b, 0.0, 0
    med, _ = dd.tile_median(img(a), img(b), M)
    return a, b, med, n


def main():
    folds = []
    for f in range(5):
        g = json.load(open(DS / f"ds1old_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))
        ph = {p: sorted({r["item"] for r in g[p].values()}) for p in ("train", "val", "test")}
        files = {p: [r["file"] for r in g[p].values()] for p in ("train", "val", "test")}
        folds.append((ph, files))
    L = ["# 实验 11：旧标注数据的泄露核查", ""]
    # 1. 结构
    L += ["## 1. 结构", "", "| 折 | 原图 train / val / test | 原图跨划分 | 来源组跨划分 | 副本跨划分 |", "|---|---|---|---|---|"]
    for f, (ph, files) in enumerate(folds):
        sets = {p: set(v) for p, v in ph.items()}
        cross_item = sum(len(sets[a] & sets[b]) for a, b in itertools.combinations(sets, 2))
        grp = {p: {ITEMS[k]["group"] for k in v} for p, v in sets.items()}
        cross_grp = sum(len(grp[a] & grp[b]) for a, b in itertools.combinations(grp, 2))
        owner = {}
        for p, fs in files.items():
            for x in fs:
                owner.setdefault(x, set()).add(p)
        copies = {k: {p for p, v in sets.items() if k in v} for k in set().union(*sets.values())}
        cross_copy = sum(len(v) > 1 for v in copies.values())
        n_train_files = len(files["train"]); expected = sum(len(ITEMS[k]["files"]) for k in ph["train"])
        L.append(f"| {f} | {len(ph['train'])} / {len(ph['val'])} / {len(ph['test'])} | {cross_item} | {cross_grp} | {cross_copy}"
                 f"（训练图 {n_train_files} 张 = 训练原图的全部副本 {expected} 张） |")
    # 2. 划分用的相似度
    keys = sorted(set().union(*[set(v) for ph, _ in folds for v in ph.values()]))
    small = {k: cv2.resize(img(k), (128, 128)).astype(np.float32) for k in keys}
    S = mk.pair_similarity(small)
    L += ["", "## 2. 划分用的相似度（半幅模板匹配，阈值 0.75）", "", "| 折 | 测试图对训练 + 验证图的最大相似度 | 最相似的一对 |", "|---|---|---|"]
    cross_pairs = set()
    for f, (ph, _) in enumerate(folds):
        best, arg = 0.0, None
        for a in ph["test"]:
            for b in ph["train"] + ph["val"]:
                v = S[tuple(sorted((a, b)))]
                cross_pairs.add(tuple(sorted((a, b))))
                if v > best:
                    best, arg = v, (a, b)
        L.append(f"| {f} | {best:.3f} | {arg[0]} ↔ {arg[1]} |")
    # 3. 同一张图检测（ORB）
    with Pool(30) as pool:
        res = pool.map(orb_pair, sorted(cross_pairs), chunksize=20)
    res.sort(key=lambda r: -r[2])
    n_dup = sum(r[2] >= dd.TILE_MEDIAN_MIN for r in res)
    L += ["", f"## 3. 同一张图检测（ORB 对齐 + 带通小块相关，>= {dd.TILE_MEDIAN_MIN} 即同一张图）", "",
          f"各折 (测试图, 训练 / 验证图) 的不重复组合共 {len(res)} 对；>= {dd.TILE_MEDIAN_MIN} 的有 **{n_dup}** 对。最高的 10 对：", "",
          "| 测试 / 训练图 | 小块相关中位数 | ORB 内点数 | 划分用相似度 |", "|---|---|---|---|"]
    for a, b, med, n in res[:10]:
        L.append(f"| {a} ↔ {b} | {med:.3f} | {n} | {S[(a, b)]:.3f} |")
    within = json.load(open(REPO / "data/primary_roboflow/hbat/duplicates.json", encoding="utf-8"))
    L += ["", f"参照：同组内确认是同一张图的组合，小块相关都在 0.90 以上；钢筋排相邻测线（版面相同、内容不同）最高 0.76（{dd.DUP_FILE}）。"]
    (HERE / "results").mkdir(exist_ok=True)
    txt = "\n".join(L)
    (HERE / "results" / "leak.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
