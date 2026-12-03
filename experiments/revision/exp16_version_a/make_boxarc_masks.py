"""实验 16 补充 ①：由框反推的伪 band 监督掩码（只用框、但知道目标是双曲线）—— 回答"必须手工标 band 吗"。

    python make_boxarc_masks.py [--datasets <datasets 目录>] [--check-only]

每个检测框（gt_boxes.json 的 boxes = HBAT 派生框，与 masks_box 用的是同一组框）用实验 0 / 6 已有的
box_to_curve 规则反推一条伪双曲线：顶点 = 框上边中点下 th/2，半宽 = 框宽 / 2，slope 由框高解出，
厚度 th = min(16, max(2, 框高 / 2))（以上都在 224 输入坐标里算；数据集 1 的原图 640，先缩到 224 算、再按比例放回）。
然后用 HBAT 自己的 band_mask 画在原图坐标上（与 masks_band 同一个光栅化函数），写到
  <数据集>/masks_boxarc/{train,val,test}/<stem>.png
文件列表与 masks_box 完全相同（同一组图，所以各 arm 的训练集逐张相同）。
自检：①这组框重画的实心框与 masks_box 逐像素相同；②伪曲线的外接框与原框的 IoU。
统计：伪 band 与真实 band 的像素 IoU、真实 band 像素被伪 band 覆盖的比例（训练集）→ results/boxarc_masks.md。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tools" / "annotation"))
sys.path.insert(0, str(HERE.parent / "shared"))
import hbat  # noqa: E402
from common import render_box_mask  # noqa: E402

IMG = 224
TH_REF = 16.0
SETS = ("ds2", "ds1", "ds1old")


def box_to_curve(box):
    """与 exp0/train_curve.box_to_curve、exp6_band_read/train_read.box_curve 相同（224 输入坐标）。"""
    x1, y1, x2, y2 = box
    th = min(TH_REF, max(2.0, (y2 - y1) / 2.0))
    xv, yv, w = (x1 + x2) / 2.0, y1 + th / 2.0, max(1.0, (x2 - x1) / 2.0)
    y_edge = max(yv + 1.0, y2 - th / 2.0)
    a = max(1.0, abs(yv)); q = (y_edge - yv) / a + 1.0
    s = a * math.sqrt(max(q * q - 1.0, 1e-6)) / w
    return xv, yv, float(np.clip(s, 0.5, 10.0)), w, th


def pseudo_obj(box, size):
    """原图坐标的框 → 原图坐标的 HBAT 对象（slope 与尺度无关）。"""
    W, H = size
    k = IMG / W
    assert abs(IMG / H - k) < 1e-9, size          # 两个数据集都是正方形
    xv, yv, s, w, th = box_to_curve([c * k for c in box])
    return {"x_vertex": xv / k, "y_vertex": yv / k, "slope": s, "span": 2 * w / k, "thickness": th / k, "tail": 0.0}


def render(objs, size):
    w, h = size
    u = np.zeros((h, w), np.uint8)
    for o in objs:
        u = np.maximum(u, np.array(hbat.band_mask(o, (w, h)), np.uint8))
    return u


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=str(HERE.parent / "shared" / "datasets"))
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    root = Path(a.datasets)
    L = ["# 伪 band（由框反推）掩码的统计", "",
         "训练集，5 折合并（同一张图在不同折里会重复计）。像素 IoU = 伪 band 与真实 band 的并集上的交并比；"
         "覆盖率 = 真实 band 像素落在伪 band 里的比例；外接框 IoU = 伪曲线的 HBAT 外接框与原框。", "",
         "| 数据集 | 图数 | 框数 | 像素 IoU | 真实 band 覆盖率 | 伪 band 面积 / 真实 band 面积 | 外接框 IoU 中位数 |", "|---|---|---|---|---|---|---|"]
    for ds in SETS:
        I = U = Cb = Cp = 0
        n_img = n_box = 0
        biou = []
        for f in range(5):
            d = root / f"{ds}_f{f}_s100_hbatbox"
            gt = json.load(open(d / "gt_boxes.json", encoding="utf-8"))
            out = d / "masks_boxarc"
            for ph in ("train", "val", "test"):
                stems = sorted(p.stem for p in (d / "masks_box" / ph).glob("*.png"))
                assert set(stems) == set(gt[ph]), (ds, f, ph)
                if not a.check_only:
                    (out / ph).mkdir(parents=True, exist_ok=True)
                for stem in stems:
                    r = gt[ph][stem]
                    size = (r["width"], r["height"])
                    ref_box = np.array(Image.open(d / "masks_box" / ph / f"{stem}.png"))
                    assert np.array_equal(ref_box, render_box_mask(r["boxes"], size)), (ds, f, ph, stem)
                    objs = [pseudo_obj(b, size) for b in r["boxes"]]
                    m = render(objs, size)
                    if not a.check_only:
                        Image.fromarray(m).save(out / ph / f"{stem}.png")
                    if ph == "train":
                        band = np.array(Image.open(d / "masks_band" / ph / f"{stem}.png")) > 0
                        p = m > 0
                        I += (band & p).sum(); U += (band | p).sum(); Cb += band.sum(); Cp += p.sum()
                        n_img += 1; n_box += len(r["boxes"])
                        for b, o in zip(r["boxes"], objs):
                            hb = hbat.hyperbola_to_bbox(o, size)
                            if hb is not None:
                                biou.append(iou(b, [hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"]]))
        L.append(f"| {ds} | {n_img} | {n_box} | {I / U:.3f} | {I / Cb:.3f} | {Cp / Cb:.2f} | {np.median(biou):.3f} |")
        print(L[-1], flush=True)
    print("自检通过：gt_boxes.json 的框重画的实心框与 masks_box 逐像素相同", flush=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "boxarc_masks.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
