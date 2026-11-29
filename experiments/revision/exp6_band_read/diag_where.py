"""实验 6 诊断：oracle 网络换成 band arm 预测的点之后掉分，错在目标附近的格子还是背景格子（只推理）。
按 GT center cell 的 3×3 邻域划分格子，两部分分别用真实模板或预测点。→ results/where.md"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

import train_read as tr
from diag_gap import HERE, REV, SEEDS, load
from eval_read import matched
from evaluate import ap50, collect, prf_at, select_conf

tb, K, G = tr.tb, tr.K, tr.G
VARIANTS = {"全部真实模板": ("oracle", "oracle"), "目标邻域用预测点，背景用真实模板": ("band", "oracle"),
            "目标邻域用真实模板，背景用预测点": ("oracle", "band"), "全部预测点": ("band", "band")}


def main():
    res = {n: {s: {"val": [[], [], 0], "test": [[], [], 0], "r2": [0, 0]} for s in SEEDS} for n in VARIANTS}
    for f in range(5):
        data = REV / "shared" / "datasets" / f"ds2_f{f}_s100_hbatbox"
        ann = json.load(open(json.load(open(data / "manifest.json", encoding="utf-8"))["hbat_json"], encoding="utf-8"))
        ds = {ph: tr.ReadDataset(data, ph, "oracle", ann) for ph in ("val", "test")}
        gt = json.load(open(data / "gt_boxes.json", encoding="utf-8"))
        for s in SEEDS:
            net = load("oracle", f, s); band = load("band", f, s)
            for ph in ("val", "test"):
                preds = {n: {} for n in VARIANTS}
                for i in range(len(ds[ph])):
                    img, _, _, _, _, aux, meta = ds[ph][i]
                    with torch.no_grad():
                        band(img.unsqueeze(0).to(tb.device))
                    pred = band.last_offsets[0].float().cpu()
                    near = torch.zeros(1, 1, G, G)
                    for box in ds[ph].gt[meta["stem"]]["boxes"]:
                        xi, yi = tr.cell_of(box); near[0, 0, yi, xi] = 1
                    near = F.max_pool2d(near, 3, stride=1, padding=1)[0, 0] > 0
                    net.oracle = True
                    for name, (in_near, outside) in VARIANTS.items():
                        src = {"oracle": aux[:2 * K], "band": pred}
                        off = torch.where(near[None], src[in_near], src[outside])
                        a = torch.cat([off, torch.zeros(1, G, G)])
                        preds[name][meta["stem"]] = tb.predict(net, img.unsqueeze(0), meta, 0.001, 50, a.unsqueeze(0))[0]
                for name in VARIANTS:
                    sc, tp, n = collect(preds[name], gt[ph])
                    r = res[name][s][ph]; r[0].append(sc); r[1].append(tp); r[2] += n
                    if ph == "test":
                        for stem, g in gt[ph].items():
                            res[name][s]["r2"][0] += sum(matched(preds[name][stem], g["boxes"], 0.3, k=2))
                            res[name][s]["r2"][1] += len(g["boxes"])
        print(f"fold {f} done", flush=True)
    L = ["# 实验 6 诊断：掉分错在目标格还是背景格（oracle 网络；邻域 = GT center cell 的 3×3；5 折，seed 0–2）", "",
         "| 取样点 | F1 | precision | recall | AP50 | R@2 IoU0.3 |", "|---|---|---|---|---|---|"]
    for name in VARIANTS:
        m = {k: [] for k in ("F1", "P", "R", "AP", "r2")}
        for s in SEEDS:
            r = res[name][s]
            sv, tv = np.concatenate(r["val"][0]), np.concatenate(r["val"][1])
            st, tt = np.concatenate(r["test"][0]), np.concatenate(r["test"][1])
            conf, _ = select_conf(sv, tv, r["val"][2])
            p = prf_at(st, tt, r["test"][2], conf)
            m["F1"].append(p["F1"]); m["P"].append(p["P"]); m["R"].append(p["R"])
            m["AP"].append(ap50(st, tt, r["test"][2])); m["r2"].append(r["r2"][0] / r["r2"][1])
        L.append(f"| {name} | " + " | ".join(f"{np.mean(v):.3f}" for v in m.values()) + " |")
    txt = "\n".join(L)
    (HERE / "results" / "where.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
