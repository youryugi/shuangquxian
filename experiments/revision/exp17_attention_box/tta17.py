"""实验 17 第 10 轮：推理时左右翻转平均的 band 图（不重训）。双曲线左右对称：A_tta = (A(x) + flip(A(flip(x)))) / 2。
python tta17.py --methods ctxbh ema adp [--arm band]
对本机上有 final.pth 的 run（ctxbh 从实验 16 的 runs 读，其余从 runs_screen17 读；seed 的前一半），在 runs_screen17 下写一个新来源 <pre>ba_<m>T_<arm>：
run 目录（检测结果、run_info、train_log 原样复制——检测头不读这张图）和 cache（dets / meta 原样复制，attn_{val,test}.npz 换成翻转平均的图）。"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp15_band_attention"))
import ba_common as bc  # noqa: E402,F401
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["ctxbh"]); ap.add_argument("--arm", default="band")
args = ap.parse_args()
E16 = HERE.parent / "exp16_version_a"
OUT = E16 / "runs_screen17"
SET = [("ds1", "d1_s224_", range(0, 5)), ("ds2", "c_", range(10, 15)), ("ds1old", "d1old_", range(10, 15))]
n = 0
for method in args.methods:
    M = importlib.import_module(f"methods.{method}")
    SRC = E16 / ("runs" if method == "ctxbh" else "runs_screen17")
    for ds, pre, seeds in SET:
        exp, new = f"{pre}ba_{method}_{args.arm}", f"{pre}ba_{method}T_{args.arm}"
        for seed in seeds:
            for fold in range(5):
                tag = f"f{fold}_seed{seed}"
                rd = SRC / ds / exp / tag
                if not (rd / "final.pth").exists():
                    continue
                data_dir = HERE.parent / "shared" / "datasets" / f"{ds}_f{fold}_s100_hbatbox"
                manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
                mask_dir = {"boxmask": "masks_box", "boxarc": "masks_boxarc"}.get(args.arm, "masks_band")
                model = M.build(args.arm, seed)
                model.load_state_dict(torch.load(rd / "final.pth", map_location=tb.device)); model.eval(); model.attn_override = None
                od, oc, sc = OUT / ds / new / tag, OUT / "cache" / new / tag, SRC / "cache" / exp / tag
                od.mkdir(parents=True, exist_ok=True); oc.mkdir(parents=True, exist_ok=True)
                for f in ("preds_val.json", "preds_test.json", "run_info.json", "train_log.csv"):
                    shutil.copy(rd / f, od / f)
                for phase in ("val", "test"):
                    for f in (f"dets_{phase}.json", f"meta_{phase}.json"):
                        shutil.copy(sc / f, oc / f)
                    if ds == "ds2":
                        dset = nl.AffDataset(data_dir, phase, "center", json.load(open(manifest["hbat_json"], encoding="utf-8")), mask_dir)
                    else:
                        dset = tb.PreparedDataset(data_dir, phase, mask_dir)
                    attn = {}
                    with torch.no_grad():
                        for i in range(len(dset)):
                            img, *_, meta = dset[i]
                            x = img.unsqueeze(0).to(tb.device)
                            a1 = torch.sigmoid(model(x)[3].float())
                            a2 = torch.sigmoid(model(x.flip(-1))[3].float()).flip(-1)
                            attn[meta["stem"]] = ((a1 + a2) / 2)[0, 0].cpu().numpy().astype(np.float16)
                    np.savez_compressed(oc / f"attn_{phase}.npz", **attn)
                n += 1
print(f"TTA_DONE {n} runs")
