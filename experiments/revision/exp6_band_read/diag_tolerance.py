"""实验 6 诊断：oracle 网络要多准的模板才吃得到上限（只推理）。对真实模板逐个目标加扰动；
另报 band arm 预测点到"对应目标点"（第 k 个点对第 k 个点）的距离。→ results/tolerance.md"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import torch

import train_read as tr
from diag_gap import HERE, REV, SEEDS, load
from eval_read import matched
from evaluate import ap50, collect, prf_at, select_conf

tb, K = tr.tb, tr.K
# 名称 -> (顶点平移 σ px, 半宽 log σ, slope log σ, 逐点抖动 σ px)
PERTURB = {"无扰动": (0, 0, 0, 0), "整体平移 σ=2 px": (2, 0, 0, 0), "整体平移 σ=4 px": (4, 0, 0, 0),
           "半宽 ±10%": (0, 0.10, 0, 0), "半宽 ±25%": (0, 0.25, 0, 0), "slope ±20%": (0, 0, 0.20, 0),
           "逐点抖动 σ=2 px": (0, 0, 0, 2), "逐点抖动 σ=4 px": (0, 0, 0, 4)}


class Perturbed(tr.ReadDataset):
    spec = (0, 0, 0, 0)
    err = None

    def points(self, box, obj, flip):
        assert not flip
        clean = super().points(box, obj, flip)
        sh, wd, sl, jit = self.spec
        rng = np.random.default_rng(zlib.crc32(f"{box}".encode()))
        p = clean
        if sh or wd or sl:
            if obj is not None:
                xv, yv, s, w = obj["x_vertex"], obj["y_vertex"], obj["slope"], obj["span"] / 2.0
            else:
                xv, yv, s, w = tr.box_curve(box)
            dx, dy = rng.normal(0, sh, 2) if sh else (0.0, 0.0)
            p = tr.arc_points(xv, yv, s * np.exp(rng.normal(0, sl)), w * np.exp(rng.normal(0, wd))) + np.array([dx, dy])
        if jit:
            p = p + rng.normal(0, jit, p.shape)
        if self.err is not None:
            self.err.append(float(np.median(np.linalg.norm(p - clean, axis=1))))
        return p


def main():
    res = {n: {s: {"val": [[], [], 0], "test": [[], [], 0], "r2": [0, 0]} for s in SEEDS} for n in PERTURB}
    err = {n: [] for n in PERTURB}
    pred_err = []
    for f in range(5):
        data = REV / "shared" / "datasets" / f"ds2_f{f}_s100_hbatbox"
        ann = json.load(open(json.load(open(data / "manifest.json", encoding="utf-8"))["hbat_json"], encoding="utf-8"))
        ds = {ph: Perturbed(data, ph, "oracle", ann) for ph in ("val", "test")}
        gt = json.load(open(data / "gt_boxes.json", encoding="utf-8"))
        clean = tr.ReadDataset(data, "test", "band", ann)
        for s in SEEDS:
            net = load("oracle", f, s); net.oracle = True
            band = load("band", f, s)
            with torch.no_grad():
                for i in range(len(clean)):
                    img, _, _, _, _, aux, _ = clean[i]
                    band(img.unsqueeze(0).to(tb.device))
                    d = (band.last_offsets[0].float().cpu() - aux[:2 * K]) * tr.SCALE
                    d = torch.sqrt(d[:K] ** 2 + d[K:] ** 2)          # (K, G, G)
                    for yi, xi in zip(*np.nonzero(aux[2 * K].numpy())):
                        pred_err.append(float(d[:, yi, xi].median()))
            for name, spec in PERTURB.items():
                for ph in ("val", "test"):
                    d_ = ds[ph]; d_.spec = spec
                    d_.err = err[name] if (ph == "test" and s == 0) else None
                    preds = {}
                    for i in range(len(d_)):
                        img, _, _, _, _, aux, meta = d_[i]
                        preds[meta["stem"]] = tb.predict(net, img.unsqueeze(0), meta, 0.001, 50, aux.unsqueeze(0))[0]
                    sc, tp, n = collect(preds, gt[ph])
                    r = res[name][s][ph]; r[0].append(sc); r[1].append(tp); r[2] += n
                    if ph == "test":
                        for stem, g in gt[ph].items():
                            res[name][s]["r2"][0] += sum(matched(preds[stem], g["boxes"], 0.3, k=2))
                            res[name][s]["r2"][1] += len(g["boxes"])
        print(f"fold {f} done", flush=True)
    L = ["# 实验 6 诊断：oracle 网络对模板误差的容忍度（5 折，seed 0–2）", "",
         f"band arm 预测点到对应目标点的距离（测试图 GT center cell，9 点中位数，再对目标取中位数）：**{np.median(pred_err):.1f} px**", "",
         "| 给 oracle 网络的模板 | 点误差中位数 (px) | F1 | AP50 | R@2 IoU0.3 |", "|---|---|---|---|---|"]
    for name in PERTURB:
        f1, ap, r2 = [], [], []
        for s in SEEDS:
            r = res[name][s]
            sv, tv = np.concatenate(r["val"][0]), np.concatenate(r["val"][1])
            st, tt = np.concatenate(r["test"][0]), np.concatenate(r["test"][1])
            conf, _ = select_conf(sv, tv, r["val"][2])
            f1.append(prf_at(st, tt, r["test"][2], conf)["F1"]); ap.append(ap50(st, tt, r["test"][2])); r2.append(r["r2"][0] / r["r2"][1])
        L.append(f"| {name} | {np.median(err[name]):.1f} | {np.mean(f1):.3f} | {np.mean(ap):.3f} | {np.mean(r2):.3f} |")
    txt = "\n".join(L)
    (HERE / "results" / "tolerance.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
