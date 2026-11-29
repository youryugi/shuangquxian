"""实验 6 诊断：预测取样点的 arm 为什么只拿到上限的一小部分。只做推理（读 runs/ 里的 final.pth）。

1. 看得准不准：训练图 vs 测试图上，GT center cell 的取样点到弧的距离（分 visibility）。差距大 = 过拟合。
2. 邻居格：相邻格的取样点是跟着自己平移（像模板匹配），还是钉在同一段弧上（相邻格看到一样的东西，分不出哪格是中心）。
3. 换取样点：同一个网络，把取样点换成别的来源。
   oracle 网络 + band arm 预测的点 → 点的误差会吃掉上限的多少；
   band 网络 + 真实模板          → band arm 学到的读取通路能不能用上更准的点。

    python diag_gap.py        # → results/gap.md
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import train_read as tr
from eval_read import GT, VISIBILITY, matched
from evaluate import ap50, collect, prf_at, select_conf

tb = tr.tb
HERE = Path(__file__).resolve().parent
REV = HERE.parent
K, SCALE, G = tr.K, tr.SCALE, tr.G
SEEDS = (0, 1, 2)
VARIANTS = [("oracle 网络 + 真实模板（= 上限）", "oracle", "oracle"),
            ("oracle 网络 + band arm 预测的点", "oracle", "band"),
            ("band 网络 + 自己预测的点（= 本方法）", "band", "band"),
            ("band 网络 + 真实模板", "band", "oracle")]


def load(sup, f, s):
    tb.set_seed(s)
    m = tr.ReadNet(tb.build_model(False, "concat", s), tr.BandRead(), oracle=False).to(tb.device)
    m.load_state_dict(torch.load(HERE / "runs" / "ds2" / f"read_{sup}" / f"f{f}_seed{s}" / "final.pth", map_location=tb.device))
    return m.eval()


def arc_line(obj):
    w = obj["span"] / 2.0
    xs = np.linspace(max(0.0, obj["x_vertex"] - w), min(224.0, obj["x_vertex"] + w), 400)
    return np.stack([xs, [tr.curve_y(x - obj["x_vertex"], obj["y_vertex"], obj["slope"]) for x in xs]], 1)


def abs_points(offs, xi, yi):
    return np.stack([8 * xi + offs[:K, yi, xi] * SCALE, 8 * yi + offs[K:, yi, xi] * SCALE], 1)


@torch.no_grad()
def looking(model, ds):
    """每个 GT：(visibility, 点到弧的中位距离)；以及相邻格取样点相对中心格的位移（px，格子本身移了 8 px）。"""
    rows, shift = [], []
    for i in range(len(ds)):
        img, _, _, _, _, _, meta = ds[i]
        model(img.unsqueeze(0).to(tb.device))
        offs = model.last_offsets[0].float().cpu().numpy()
        for box, obj in zip(ds.gt[meta["stem"]]["boxes"], ds.objs[meta["stem"]]):
            if obj is None:
                continue
            xi, yi = tr.cell_of(box)
            p = abs_points(offs, xi, yi)
            d = np.sqrt(((p[:, None] - arc_line(obj)[None]) ** 2).sum(-1)).min(1)
            rows.append((obj.get("visibility"), float(np.median(d))))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x2, y2 = xi + dx, yi + dy
                if 0 <= x2 < G and 0 <= y2 < G:
                    shift.append(float(np.median(np.sqrt(((abs_points(offs, x2, y2) - p) ** 2).sum(-1)))))
    return rows, shift


@torch.no_grad()
def run_variant(net, points_from, ds, band_net):
    net.oracle = True
    out = {}
    for i in range(len(ds)):
        img, _, _, _, _, aux, meta = ds[i]          # ds 的 sup = oracle：aux 是真实模板
        if points_from == "band":
            band_net.oracle = False
            band_net(img.unsqueeze(0).to(tb.device))
            aux = torch.cat([band_net.last_offsets[0].float().cpu(), torch.zeros(1, G, G)])
            net.oracle = True                       # net 可能就是 band_net
        out[meta["stem"]] = tb.predict(net, img.unsqueeze(0), meta, 0.001, 50, aux.unsqueeze(0))[0]
    return out


def main():
    look = {(sup, ph): [] for sup in ("band", "boxarc") for ph in ("train", "test")}
    shifts = {sup: [] for sup in ("band", "boxarc")}
    res = {v[0]: {s: {"val": ([], [], 0), "test": ([], [], 0), "r2": [0, 0], "preds": []} for s in SEEDS} for v in VARIANTS}
    for f in range(5):
        data = REV / "shared" / "datasets" / f"ds2_f{f}_s100_hbatbox"
        man = json.load(open(data / "manifest.json", encoding="utf-8"))
        ann = json.load(open(man["hbat_json"], encoding="utf-8"))
        ds = {ph: tr.ReadDataset(data, ph, "oracle", ann) for ph in ("train", "val", "test")}
        gt = json.load(open(data / "gt_boxes.json", encoding="utf-8"))
        for s in SEEDS:
            nets = {"band": load("band", f, s), "oracle": load("oracle", f, s)}
            for sup in ("band", "boxarc"):
                m = nets["band"] if sup == "band" else load("boxarc", f, s)
                for ph in ("train", "test"):
                    rows, sh = looking(m, ds[ph])
                    look[(sup, ph)] += rows
                    if ph == "test":
                        shifts[sup] += sh
            for name, net, src in VARIANTS:
                for ph in ("val", "test"):
                    preds = run_variant(nets[net], src, ds[ph], nets["band"])
                    sc, tp, n = collect(preds, gt[ph])
                    a, b, c = res[name][s][ph]
                    res[name][s][ph] = (a + [sc], b + [tp], c + n)
                    if ph == "test":
                        for stem, g in gt[ph].items():
                            res[name][s]["r2"][0] += sum(matched(preds[stem], g["boxes"], 0.3, k=2))
                            res[name][s]["r2"][1] += len(g["boxes"])
        print(f"fold {f} done", flush=True)

    L = ["# 实验 6 诊断：预测取样点为什么拿不到上限（5 折，seed 0–2）", "",
         "## 1. 取样点到弧的距离（GT center cell，每个目标 9 点取中位数，再对目标取中位数，px）", "",
         "| arm | 图 | 全部 | clear | medium | weak |", "|---|---|---|---|---|---|"]
    for (sup, ph), rows in look.items():
        cells = [f"{np.median([d for v, d in rows if g is None or v == g]):.1f}" for g in (None, "clear", "medium", "weak")]
        L.append(f"| read_{sup} | {ph} | " + " | ".join(cells) + " |")
    L += ["", "## 2. 相邻格的取样点相对中心格移了多少（测试图，px；格子间距 8 px）", "",
          "移 8 px = 模板跟着格子平移；移 0 px = 相邻格钉在同一段弧上，看到的东西一样。", ""]
    L += [f"- read_{sup}：中位数 {np.median(v):.1f} px（四分位 {np.percentile(v, 25):.1f} / {np.percentile(v, 75):.1f}）" for sup, v in shifts.items()]
    L += ["", "## 3. 换取样点来源（同一套权重，只换点）", "", "| 网络 + 取样点 | F1 | AP50 | R@2 IoU0.3 |", "|---|---|---|---|"]
    for name, _, _ in VARIANTS:
        f1, ap, r2 = [], [], []
        for s in SEEDS:
            r = res[name][s]
            sv, tv, nv = np.concatenate(r["val"][0]), np.concatenate(r["val"][1]), r["val"][2]
            st, tt, nt = np.concatenate(r["test"][0]), np.concatenate(r["test"][1]), r["test"][2]
            conf, _ = select_conf(sv, tv, nv)
            f1.append(prf_at(st, tt, nt, conf)["F1"]); ap.append(ap50(st, tt, nt)); r2.append(r["r2"][0] / r["r2"][1])
        L.append(f"| {name} | {np.mean(f1):.3f} | {np.mean(ap):.3f} | {np.mean(r2):.3f} |")
    txt = "\n".join(L)
    (HERE / "results" / "gap.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
