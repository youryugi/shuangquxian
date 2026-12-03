"""实验 17 第 8 轮筛选汇总（只看验证集）：band 图质量 + fit 之后的验证集 F1。
python screen17c.py cld stp stc   （参照 = ctxbh；runs_screen17；seed 的前一半）
fit 的验证集 F1 从 runs_screen17/bandbox_<ds>/sweep.md 的验证列读（测试列不读）：固定参数 = 实验 16 给旁路版 band 选中的那一组；另列各自最好的一组。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp15_band_attention"))
from methods.cld import soft_skel  # noqa: E402

RS = REV / "exp16_version_a" / "runs_screen17"
SET = [("数据集 1 新标注", "ds1", "d1_s224_", [0, 1, 2, 3, 4]), ("数据集 2", "ds2", "c_", [10, 11, 12, 13, 14]), ("数据集 1 旧标注", "ds1old", "d1old_", [10, 11, 12, 13, 14])]
FIXED = {ds: tuple(json.load(open(REV / "exp16_version_a" / "runs" / f"bandbox_{ds}" / "chosen.json"))[f"{pre}ba_ctxbh_band_fitbox"]["config"]) for _, ds, pre, _ in SET}
methods = ["ctxbh"] + sys.argv[1:]


def map_quality(ds, exp, seeds):
    """验证集：IoU（56×56，阈值 0.5，全集合并）、骨架召回 Tsens（真值骨架被预测盖住的比例）、骨架精度 Tprec。按 seed 平均。"""
    out = []
    for s in seeds:
        inter = union = ts_n = ts_d = tp_n = tp_d = 0.0
        for f in range(5):
            z = np.load(RS / "cache" / exp / f"f{f}_seed{s}" / "attn_val.npz")
            md = REV / "shared" / "datasets" / f"{ds}_f{f}_s100_hbatbox" / "masks_band" / "val"
            for stem in z.files:
                p = z[stem].astype(np.float32) > 0.5
                g = cv2.resize(cv2.imread(str(md / f"{stem}.png"), cv2.IMREAD_GRAYSCALE), p.shape[::-1], interpolation=cv2.INTER_AREA) > 127
                inter += (p & g).sum(); union += (p | g).sum()
                pt, gt = torch.from_numpy(p.astype(np.float32))[None, None], torch.from_numpy(g.astype(np.float32))[None, None]
                sp, sg = soft_skel(pt, 3), soft_skel(gt, 3)
                ts_n += float((sg * pt).sum()); ts_d += float(sg.sum()); tp_n += float((sp * gt).sum()); tp_d += float(sp.sum())
        out.append((inter / max(union, 1), ts_n / max(ts_d, 1), tp_n / max(tp_d, 1)))
    return np.mean(out, 0)


def sweep(ds, variant):
    """sweep.md 里该变体各参数组的验证集 F1 均值 {config: val}。"""
    txt = (RS / f"bandbox_{ds}" / "sweep.md").read_text(encoding="utf-8")
    sec = txt.split(f"## {variant}（")[1].split("\n## ")[0]
    out = {}
    for m in re.finditer(r"^\| (\(.*?\)) \| ([0-9.]+) \|", sec, re.M):
        out[eval(m.group(1))] = float(m.group(2))
    return out


def net_val(ds, pre, exp, seeds):
    sys.path.insert(0, str(REV / "exp16_version_a"))
    import abl16 as a
    f1 = []
    for s in seeds:
        sv, tv, nv = [], [], 0
        for f in range(5):
            x, y, n = a.ev.collect(json.load(open(RS / ds / (pre + exp) / f"f{f}_seed{s}" / "preds_val.json")), a.v2.gt(ds, f)["val"])
            sv.append(x); tv.append(y); nv += n
        f1.append(a.ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)[1])
    return float(np.mean(f1))


print("验证集，seed 的前一半。IoU / 骨架召回 / 骨架精度 | 网络输出 F1 | fit 后 F1（固定参数） | fit 后 F1（各自最好的参数）")
for title, ds, pre, seeds in SET:
    print(f"== {title}（全部类别）；固定参数 {FIXED[ds]}")
    for m in methods:
        exp = f"{pre}ba_{m}_band"
        q = map_quality(ds, exp, seeds)
        try:
            sw = sweep(ds, exp + "_fitbox")
            best = max(sw, key=sw.get)
            fit = f"{sw[FIXED[ds]]:.3f} | {sw[best]:.3f} {best}"
        except (FileNotFoundError, IndexError):
            fit = "（fit 未跑）"
        print(f"  {m:6s} {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f} | {net_val(ds, pre, f'ba_{m}_band', seeds):.3f} | {fit}")
