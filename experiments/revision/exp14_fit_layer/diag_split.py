"""诊断：同一个模型在训练集 / 验证集 / 测试集上，拟合层的"种子框 GIoU"和"合并框 GIoU"（与训练时的拟合损失同一算法、同一阈值）。

问题：c_ 预览里拟合损失让网络变差，训练记录里合并框 GIoU < 种子框 GIoU。如果训练集上 wh 头已经把框学得很准，
union 只会把框弄大，拟合损失唯一的信号就是"别让拟合框比种子框大"——而推理时 fit 的价值恰恰是把 wh 头没框全的目标扩出来。
这里看同一个模型在三个划分上的差（合并 − 种子）是否反号。

    python diag_split.py --exps c_off_band c_fl_band c_off_boxmask --seeds 0 1 2 3 4
输出 results/diag_split.md。种子框都取真值目标正样本格上解码出的框（不经过热图 / NMS），模型在 eval 模式，训练集不做增广。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
sys.path.insert(0, str(HERE))
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
import fit_hyperbola as fh  # noqa: E402
import fit_layer as fl  # noqa: E402

DATA = REV / "shared" / "datasets_v2"


@torch.no_grad()
def run_one(exp, fold, seed, t):
    data_dir = DATA / f"ds2_f{fold}_s100_hbatbox"
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
    arm = "boxmask" if "boxmask" in exp else "band"
    mask_dir = "masks_box" if arm == "boxmask" else "masks_band"
    model = nl.build("off", arm, seed)
    model.load_state_dict(torch.load(HERE / "runs" / "ds2" / exp / f"f{fold}_seed{seed}" / "final.pth", map_location=tb.device))
    model.eval()
    out = {}
    for ph in ("train", "val", "test"):
        ds = nl.AffDataset(data_dir, ph, "center", ann, mask_dir)
        dl = DataLoader(ds, batch_size=tb.BATCH, shuffle=False, num_workers=0, collate_fn=tb.collate)
        gs, gm, gf, i_s, i_m, nf, ns = [], [], [], [], [], 0, 0
        for img, hm, wh, off, weight, band, _ in dl:
            img, wh, off, weight = [x.to(tb.device) for x in (img, wh, off, weight)]
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                _, wh_p, off_p, a_logit = model(img)
            _, st = fl.fit_loss(a_logit, wh_p, off_p, wh, off, weight, t, 0.5, "union", per_target=True)
            if st["n_fit"]:
                gs += st["giou_seed_all"]; gm += st["giou_merged_all"]; gf += st["giou_fit_all"]
                i_s += st["iou_seed_all"]; i_m += st["iou_merged_all"]
            nf += st["n_fit"]; ns += st["n_skip"]
        i_s, i_m = np.array(i_s), np.array(i_m)
        out[ph] = dict(n_fit=nf, n_skip=ns, giou_seed=float(np.mean(gs)) if gs else None, giou_merged=float(np.mean(gm)) if gm else None,
                       giou_fit=float(np.mean(gf)) if gf else None,
                       hit_seed=float(np.mean(i_s >= 0.5)) if len(i_s) else None, hit_merged=float(np.mean(i_m >= 0.5)) if len(i_m) else None,
                       gain=float(np.mean((i_s < 0.5) & (i_m >= 0.5))) if len(i_s) else None,
                       loss=float(np.mean((i_s >= 0.5) & (i_m < 0.5))) if len(i_s) else None,
                       frac_better=float(np.mean(np.array(gm) > np.array(gs) + 1e-6)) if gs else None,
                       frac_worse=float(np.mean(np.array(gm) < np.array(gs) - 1e-6)) if gs else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["c_off_band", "c_fl_band", "c_off_boxmask"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--t", type=float, default=0.7)
    a = ap.parse_args()
    fh.configure_slopes("ds2")
    res = {}
    for exp in a.exps:
        for f in a.folds:
            for s in a.seeds:
                res[f"{exp}/f{f}_seed{s}"] = r = run_one(exp, f, s, a.t)
                print(exp, f, s, {ph: (v["giou_seed"], v["giou_merged"]) for ph, v in r.items()}, flush=True)
    json.dump(res, open(HERE / "results" / "diag_split.json", "w"), indent=1)
    L = ["# 诊断：拟合层在训练 / 验证 / 测试集上把框变好还是变差", "",
         f"同一个模型，真值目标正样本格上解码出的框作种子，band 阈值 {a.t}，union 合并（与训练时的拟合损失相同）。"
         f"5 折 × seed {a.seeds} 平均；训练集不做增广，模型 eval 模式。只统计参与拟合的目标。", "",
         "| 组 | 划分 | 参与拟合的比例 | 种子框 GIoU | 拟合框单独 GIoU | 合并框 GIoU | 合并 − 种子 | GIoU 变好 / 变差的比例 | IoU ≥ 0.5：种子 → 合并 | 跨过 0.5：新增 / 丢失 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for exp in a.exps:
        for ph in ("train", "val", "test"):
            rows = [v[ph] for k, v in res.items() if k.startswith(exp + "/") and v[ph]["giou_seed"] is not None]
            m = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
            part = np.mean([r["n_fit"] / max(r["n_fit"] + r["n_skip"], 1) for r in rows])
            L.append(f"| {exp} | {ph} | {part:.3f} | {m('giou_seed'):.3f} | {m('giou_fit'):.3f} | {m('giou_merged'):.3f} | {m('giou_merged') - m('giou_seed'):+.3f} | "
                     f"{m('frac_better'):.3f} / {m('frac_worse'):.3f} | {m('hit_seed'):.3f} → {m('hit_merged'):.3f} | {m('gain'):.3f} / {m('loss'):.3f} |")
    (HERE / "results" / "diag_split.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
