"""实验 13：判断依据落在哪里（只做推理，从 final.pth 重建模型）。对每个 run 写 evidence.json。

两个量（都在原始测试图上、不改图）：
  own_band   每个有 band 参数的目标：它的正样本格（框中心或框反推顶点，与训练一致）的热图 logit 对输入图求梯度，
             |梯度| 落在它自己 band 上的比例（band 区域 = 实验 5 / 10 的编辑区域：厚度 × 1.25、下方延伸 1 倍厚度盖住振铃）。
             与实验 10 的"依据落在自己 band 上的占比"同一定义。只算数据集 2。
  union_out  每张图：所有正样本格 logit 之和的 |梯度| 落在本图 band 掩码（扩 1 格 = 4 px）以外的比例（就是 ① 训练时压的那个量）。

    python evidence.py --runs <runs 根目录> --exps c_off_none c_ev_band ... --seeds 0 1 2 3 4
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
for p in ("exp1_basic", "shared", "exp5_signal_edit", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
import train_pos as tp  # noqa: E402
import train_ev as te_mod  # noqa: E402
import signal_edit as se  # noqa: E402

DATA = REV / "shared" / "datasets"


def load_model(rd):
    ri = json.load(open(rd / "run_info.json", encoding="utf-8"))
    if ri.get("method") in ("ev", "lw"):
        model = te_mod.build(ri["method"], ri["arm"], ri["seed"])
    elif "method" not in ri:                         # 实验 1 的 train_basic.py run（只用于核对与实验 10 一致）
        A = ri["args"]
        model = tb.build_model(A["mode"] == "abs", A["fuse"], A["seed"], oracle=False, det_stride=A["det_stride"],
                               attn_arch=A["attn_head"], generic=A.get("attn_block", "none"))
    else:
        nl.EPS = ri.get("eps", 0.02)
        model = nl.build(ri["method"], ri["arm"], ri["seed"])
    model.load_state_dict(torch.load(rd / "final.pth", map_location=tb.device))
    return model.float().eval(), ri


def run_one(rd, ds):
    model, ri = load_model(rd)
    fold, pos = ri["fold"], ri.get("pos", "center")
    data = DATA / f"{ds}_f{fold}_s100_hbatbox"
    if ds == "ds2":
        ann = json.load(open(json.load(open(data / "manifest.json"))["hbat_json"], encoding="utf-8"))
        dset = nl.AffDataset(data, "test", pos, ann, "masks_band")
    else:
        dset = tb.PreparedDataset(data, "test", "masks_band")
    own, union = [], []
    for i in range(len(dset)):
        img, _, _, _, posmap, band, meta = dset[i]
        x = img.unsqueeze(0).to(tb.device).requires_grad_(True)
        logit = model(x)[0]
        frac, ok = te_mod.evidence_outside(logit, x, posmap.unsqueeze(0).to(tb.device), band.unsqueeze(0).to(tb.device), create_graph=False)
        if ok.any():
            union.append(float(frac[0]))
        if ds != "ds2":
            continue
        stem = meta["stem"]
        for box, obj in zip(dset.gt[stem]["boxes"], dset.objs[stem]):
            if obj is None:
                continue
            fx, fy = tp.positives(pos if pos == "boxtop" else "center", tuple(box), obj, False)[0]
            xi, yi = int(np.clip(round(fx), 0, tp.G - 1)), int(np.clip(round(fy), 0, tp.G - 1))
            x.grad = None
            g, = torch.autograd.grad(model(x)[0][0, 0, yi, xi], x)
            sal = g[0, 0].abs().cpu().numpy().astype(np.float64)
            m = se.target_mask(obj, 1.0, 1.25) > 0.5
            own.append(float(sal[m].sum() / max(sal.sum(), 1e-30)))
    out = {"own_band": float(np.mean(own)) if own else None, "n_targets": len(own),
           "union_out": float(np.mean(union)) if union else None, "n_images": len(union)}
    json.dump(out, open(rd / "evidence.json", "w"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    a = ap.parse_args()
    for exp in a.exps:
        ds = "ds1old" if exp.startswith("d1old_") else "ds1" if exp.startswith("d1_") else "ds2"
        for f in range(5):
            for s in a.seeds:
                rd = Path(a.runs) / ds / exp / f"f{f}_seed{s}"
                if (rd / "final.pth").exists() and not (rd / "evidence.json").exists():
                    run_one(rd, ds)
        print(f"{exp} done", flush=True)


if __name__ == "__main__":
    main()
