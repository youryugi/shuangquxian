"""实验 17 第 5 轮，第一步：给每张图生成"存好的预测图"（二值，224×224 PNG）。

    python xfit17.py --ds ds2 --fold 0 --seed 10 [--kind band|box] [--k 3]

模型 = 旁路版（ctxbh，检测损失 + 掩码损失，与实验 16 相同）。
  训练图：按 item 分成 k 份，每份的图由"没见过这一份"的模型预测 → masks_xf<kind>_s<seed>/train/
          样本内对照：由同 seed 的全量模型（实验 16 的 ctxbh run）预测 → masks_ins<kind>_s<seed>/train/
  验证 / 测试图：都由全量模型预测，两个目录内容相同。
交叉拟合的模型只见过 (k − 1)/k 的训练图，所以它的图可能比测试时的图略差（方向与样本内相反）。"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp15_band_attention"))
import train_ba as T  # noqa: E402

tb, nl, tp = T.tb, T.nl, T.tp
M = importlib.import_module("methods.ctxbh")
PRE = {"ds2": "c_", "ds1old": "d1old_", "ds1": "d1_s224_"}


def make(ds, data_dir, phase, mask_dir):
    if ds != "ds2":
        return tb.PreparedDataset(data_dir, phase, mask_dir)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    return nl.AffDataset(data_dir, phase, "center", json.load(open(manifest["hbat_json"], encoding="utf-8")), mask_dir)


def train(arm, seed, tr, ds):
    tb.set_seed(seed)
    view = tb.AugWrapper(tr) if ds == "ds2" else tb.OneCopyWrapper(tr, True)
    g = torch.Generator(); g.manual_seed(seed)
    tl = DataLoader(view, batch_size=tb.BATCH, shuffle=True, num_workers=1, persistent_workers=True,
                    worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=g)
    model = M.build(arm, seed); model.attn_override = None
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    for _ in range(tb.EPOCHS):
        model.train()
        for img, hm, wh, off, weight, band, _m in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device) for t in (img, hm, wh, off, weight, band)]
            model.aux = {}
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                hl, whp, offp, al = model(img, band)
                loss = tp.focal_weighted(hl, hm, weight) + tb.masked_l1(whp, wh, weight) + tb.masked_l1(offp, off, weight) + 0.7 * tb.attn_loss_abs(al, band)
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


@torch.no_grad()
def write(model, dset, idxs, outs, ref=None):
    """把 idxs 这些图的预测图写到 outs 的每个目录；返回与监督掩码的 (交, 并)。"""
    I = U = 0
    for i in idxs:
        img, *_, band, meta = dset[i]
        a = torch.sigmoid(model(img.unsqueeze(0).to(tb.device))[3][0, 0]).float().cpu().numpy() > 0.5
        b = band[0].numpy() > 0.5
        I += int((a & b).sum()); U += int((a | b).sum())
        png = np.kron(a.astype(np.uint8), np.ones((4, 4), np.uint8)) * 255
        for o in outs:
            cv2.imwrite(str(o / f"{meta['stem']}.png"), png)
    return I, U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kind", default="band", choices=["band", "box"]); ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    arm, sup = ("band", "masks_band") if a.kind == "band" else ("boxmask", "masks_box")
    d = REV / "shared" / "datasets" / f"{a.ds}_f{a.fold}_s100_hbatbox"
    xf, ins = d / f"masks_xf{a.kind}_s{a.seed}", d / f"masks_ins{a.kind}_s{a.seed}"
    if (xf / "done.json").exists():
        print("already done", xf); return
    for o in (xf, ins):
        for ph in ("train", "val", "test"):
            (o / ph).mkdir(parents=True, exist_ok=True)
    stat = {}
    full = M.build(arm, a.seed); full.attn_override = None
    full.load_state_dict(torch.load(REV / "exp16_version_a" / "runs" / a.ds / f"{PRE[a.ds]}ba_ctxbh_{arm}" / f"f{a.fold}_seed{a.seed}" / "final.pth", map_location=tb.device))
    full.eval()
    for ph in ("val", "test"):
        dset = make(a.ds, d, ph, sup)
        I, U = write(full, dset, range(len(dset)), [xf / ph, ins / ph]); stat[ph] = I / max(U, 1)
    tr = make(a.ds, d, "train", sup)
    I, U = write(full, tr, range(len(tr)), [ins / "train"]); stat["train_ins"] = I / max(U, 1)
    del full
    stems = list(tr.stems)
    items = sorted({tr.gt[s].get("item", s) for s in stems})
    perm = np.random.RandomState(a.seed).permutation(len(items))
    part = {items[j]: r % a.k for r, j in enumerate(perm)}
    I = U = 0
    for k in range(a.k):
        sub = make(a.ds, d, "train", sup)
        sub.stems = [s for s in stems if part[tr.gt[s].get("item", s)] != k]
        model = train(arm, a.seed, sub, a.ds)
        i, u = write(model, tr, [j for j, s in enumerate(stems) if part[tr.gt[s].get("item", s)] == k], [xf / "train"]); I += i; U += u
        del model
    stat["train_xf"] = I / max(U, 1)
    assert len(list((xf / "train").glob("*.png"))) == len(stems)
    json.dump(stat, open(xf / "done.json", "w"))
    print(a.ds, a.fold, a.seed, a.kind, {k: round(v, 3) for k, v in stat.items()}, flush=True)


if __name__ == "__main__":
    main()
