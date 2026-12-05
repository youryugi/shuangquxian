"""诊断：训练集上 fit 还有没有用武之地。

diag_fitgain.py 显示推理时 fit 的增益来自"峰值偏离目标中心、框偏小"的检测（扩全 + 重复检测收拢后被 NMS 去掉）。
如果网络在训练集上已经不产生这种检测（过拟合，峰值都在中心、框都准），那么不管种子怎么取，用训练集算拟合损失都没有信号。
这里把训练好的模型在训练集（不增广）上按推理流程导出检测，用 <exp>_fitbox 选中的同一组参数 fit，和测试集对比 TP / FP / F1 的变化。
分数阈值用各自在合并验证集上选的值（与结果表相同）。

    python diag_train_fit.py --exps c_off_band c_fl_band --seeds 0 1 2 3 4   → results/diag_train_fit.md
输出写在 runs_diag/（不入库）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import fit_hyperbola as fh  # noqa: E402
import fit_layer as fl  # noqa: E402
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
from infer_bandbox import nms  # noqa: E402
from refine_with_band import attn_to_band, input_hw  # noqa: E402
from train_path import export_and_cache  # noqa: E402

RUNS, DATA, DIAG = HERE / "runs", REV / "shared" / "datasets_v2", HERE / "runs_diag"
FOLDS = range(5)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def conf_of(exp, s):
    sc, tp, n = [], [], 0
    for f in FOLDS:
        g = json.load(open(DATA / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))["val"]
        a, b, k = ev.collect(json.load(open(RUNS / "ds2" / exp / f"f{f}_seed{s}" / "preds_val.json")), g); sc.append(a); tp.append(b); n += k
    return ev.select_conf(np.concatenate(sc), np.concatenate(tp), n)[0]


def train_dets(exp, f, s):
    rd, cd = DIAG / "ds2" / exp / f"f{f}_seed{s}", DIAG / "cache" / exp / f"f{f}_seed{s}"
    if not (cd / "dets_train.json").exists():
        data_dir = DATA / f"ds2_f{f}_s100_hbatbox"
        manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
        ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
        arm = "boxmask" if "boxmask" in exp else "band"
        tb.set_seed(s)
        model = nl.build("off", arm, s)
        model.load_state_dict(torch.load(RUNS / "ds2" / exp / f"f{f}_seed{s}" / "final.pth", map_location=tb.device))
        ds = nl.AffDataset(data_dir, "train", "center", ann, "masks_box" if arm == "boxmask" else "masks_band")
        rd.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            export_and_cache(model, ds, rd, cd, "train", "center")
    return json.load(open(cd / "dets_train.json")), json.load(open(cd / "meta_train.json")), np.load(cd / "attn_train.npz")


def fitted(dets, metas, z, cfg):
    t, s_seed, mode, nms_thr = cfg
    stems = sorted(dets)
    bands = np.stack([attn_to_band(z[st].astype(np.float32), t, input_hw(metas[st])) for st in stems])
    img, boxes, keys = [], [], []
    for i, st in enumerate(stems):
        sx, sy = metas[st]["scale"]
        if bands[i].any():
            for j, d in enumerate(dets[st]):
                if d[4] >= s_seed:
                    img.append(i); boxes.append((d[0] * sx, d[1] * sy, d[2] * sx, d[3] * sy)); keys.append((st, j))
    res = fl.fit_seeds_gpu(fl.maps_from_band(bands, DEV), img, boxes) if boxes else []
    H, W = bands.shape[1:]
    fits = {st: {} for st in stems}
    for (st, j), r in zip(keys, res):
        fits[st][str(j)] = None if r is None else {"box": fh.fit_box(r, H, W), "support": r["support"]}
    return {st: nms(fh.apply_fits(d, fits[st], metas[st]["scale"], s_seed, mode), nms_thr) for st, d in dets.items()}


def prf(preds_by_fold, ph, conf):
    sc, tp, n = [], [], 0
    for f in FOLDS:
        g = json.load(open(DATA / f"ds2_f{f}_s100_hbatbox" / "gt_boxes.json", encoding="utf-8"))[ph]
        a, b, k = ev.collect(preds_by_fold[f], g); sc.append(a); tp.append(b); n += k
    return ev.prf_at(np.concatenate(sc), np.concatenate(tp), n, conf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["c_off_band", "c_fl_band"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    fh.configure_slopes("ds2")
    chosen = json.load(open(RUNS / "chosen_c_s5.json", encoding="utf-8"))
    L = ["# 诊断：训练集上 fit 还有没有用武之地", "",
         "训练好的模型在训练集（不增广）上按推理流程出检测，用 `<exp>_fitbox` 选中的参数 fit；分数阈值用各自在合并验证集上选的值。"
         f"5 折合并，seed {a.seeds}，数字为每个 seed 的平均。测试集一行取自已有的 run（同一阈值、同一参数）。", "",
         "| 组 | 划分 | 网络直接输出 F1（TP / FP / FN） | + fit F1（TP / FP / FN） | ΔF1 | ΔTP | ΔFP |", "|---|---|---|---|---|---|---|"]
    for exp in a.exps:
        cfg = tuple(chosen[exp + "_fitbox"]["config"])
        acc = {ph: [] for ph in ("train", "test")}
        for s in a.seeds:
            c0, c1 = conf_of(exp, s), conf_of(exp + "_fitbox", s)
            p0, p1 = {}, {}
            for f in FOLDS:
                dets, metas, z = train_dets(exp, f, s)
                p0[f] = json.load(open(DIAG / "ds2" / exp / f"f{f}_seed{s}" / "preds_train.json"))
                p1[f] = fitted(dets, metas, z, cfg)
            acc["train"].append((prf(p0, "train", c0), prf(p1, "train", c1)))
            t0 = {f: json.load(open(RUNS / "ds2" / exp / f"f{f}_seed{s}" / "preds_test.json")) for f in FOLDS}
            t1 = {f: json.load(open(RUNS / "ds2" / (exp + "_fitbox") / f"f{f}_seed{s}" / "preds_test.json")) for f in FOLDS}
            acc["test"].append((prf(t0, "test", c0), prf(t1, "test", c1)))
            print(exp, s, {ph: (round(v[-1][0]["F1"], 3), round(v[-1][1]["F1"], 3)) for ph, v in acc.items()}, flush=True)
        for ph, v in acc.items():
            m = lambda i, k: np.mean([x[i][k] for x in v])  # noqa: E731
            L.append(f"| {exp} | {ph} | {m(0, 'F1'):.3f}（{m(0, 'TP'):.0f} / {m(0, 'FP'):.0f} / {m(0, 'FN'):.0f}） | "
                     f"{m(1, 'F1'):.3f}（{m(1, 'TP'):.0f} / {m(1, 'FP'):.0f} / {m(1, 'FN'):.0f}） | {m(1, 'F1') - m(0, 'F1'):+.3f} | "
                     f"{m(1, 'TP') - m(0, 'TP'):+.1f} | {m(1, 'FP') - m(0, 'FP'):+.1f} |")
    (HERE / "results" / "diag_train_fit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
