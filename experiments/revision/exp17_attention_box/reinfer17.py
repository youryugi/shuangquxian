"""实验 17 第 7 轮：同一个 cwa / cwg 模型，换读出方式重新推理验证集（不重训）。
python reinfer17.py --methods cwa cwg [--runs runs_screen17] [--phase val]
对本机上有 final.pth 的每个 run，写 <runs>/<ds>/<exp>__<cfg>/f<f>_seed<s>/preds_<phase>.json：
  reg  = 只用回归框（同一个模型，不用注意力）；u11 = union + Voronoi 归属 + 补 1 列断点（训练后默认导出的就是它）；
  u00  = union，不做归属、不补断点；r00 = 只用注意力框（replace），不做归属、不补断点。"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp15_band_attention"))
import ba_common as bc  # noqa: E402,F401
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402

CFG = {"reg": dict(mode="reg"), "u11": dict(mode="union", own=True, gap=1), "u00": dict(mode="union", own=False, gap=0), "r00": dict(mode="replace", own=False, gap=0)}
ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["cwa", "cwg"]); ap.add_argument("--runs", default="runs_screen17"); ap.add_argument("--phase", default="val")
ap.add_argument("--arm", default="band")
args = ap.parse_args()
C = importlib.import_module("methods.cwa")
R = HERE.parent / "exp16_version_a" / args.runs
n = 0
for method in args.methods:
    M = importlib.import_module(f"methods.{method}")
    for ds, pre in (("ds1", "d1_s224_"), ("ds2", "c_"), ("ds1old", "d1old_")):
        exp = f"{pre}ba_{method}_{args.arm}"
        for rd in sorted((R / ds / exp).glob("f*_seed*")):
            if not (rd / "final.pth").exists():
                continue
            fold, seed = int(rd.name.split("_")[0][1:]), int(rd.name.split("seed")[1])
            data_dir = HERE.parent / "shared" / "datasets" / f"{ds}_f{fold}_s100_hbatbox"
            manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
            mask_dir = {"boxmask": "masks_box", "boxarc": "masks_boxarc"}.get(args.arm, "masks_band")
            if ds == "ds2":
                dset = nl.AffDataset(data_dir, args.phase, "center", json.load(open(manifest["hbat_json"], encoding="utf-8")), mask_dir)
            else:
                dset = tb.PreparedDataset(data_dir, args.phase, mask_dir)
            model = M.build(args.arm, seed)
            model.load_state_dict(torch.load(rd / "final.pth", map_location=tb.device)); model.eval(); model.attn_override = None
            for name, cfg in CFG.items():
                C.OPTS.update(cfg)
                preds = {}
                with torch.no_grad():
                    for i in range(len(dset)):
                        img, *_, meta = dset[i]
                        preds[meta["stem"]], _ = tb.predict(model, img.unsqueeze(0), meta, 0.001, 50)
                od = R / ds / f"{exp}__{name}" / rd.name
                od.mkdir(parents=True, exist_ok=True)
                json.dump(preds, open(od / f"preds_{args.phase}.json", "w"))
            n += 1
print(f"REINFER_DONE {n} runs")
