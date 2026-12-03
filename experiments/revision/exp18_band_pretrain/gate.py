"""实验 18 门槛实验：只训练 band 监督（不算检测损失），看预测 band 在数据集 2 验证集上的 IoU。

    # 零样本：ds1（新标注，只取 pipe，train + val + test 全部原图）训练 → ds2 各折验证集
    python gate.py --arm zs_pipe --src ds1_f0_s100_hbatbox:train,val,test:pipe --eval ds2_f{0..4}_s100_hbatbox --seed 0
    # 域内参照：ds2 第 k 折训练集 → 同一折验证集
    python gate.py --arm in_ds2 --src ds2_f0_s100_hbatbox:train:all --eval ds2_f0_s100_hbatbox --fold-tag 0 --seed 0
    # 预训练后只用 band 损失微调：--init 载入 down1–3 + attn_head
    python gate.py --arm ft_pipe --init runs/zs_pipe/seed0/final.pth --src ds2_f0_s100_hbatbox:train:all ...

模型、注意力头、损失、优化器、轮数、batch 都取自 exp1_basic/train_basic.py（AttnBBoxNet，conv 头接 f3，BCE + Dice，
Adam 5e-4，bf16，120 轮，水平翻转）。检测头照常建出来但不算损失、没有梯度。
同一原图的多份副本（ds1 训练集 3 份）每轮随机取一份，一轮的样本数 = 原图数。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp1_basic"))
import train_basic as tb  # noqa: E402

PRETRAINED_PREFIXES = ("down1.", "down2.", "down3.", "attn_head.")   # band 损失能训练到的部分


class BandOnly(Dataset):
    """每个原图一个样本：随机取一份副本、0.5 概率翻转，只返回（图，band）。"""

    def __init__(self, groups):
        self.groups = groups          # [(PreparedDataset, [idx, ...]), ...]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        ds, idxs = self.groups[i]
        j = idxs[min(int(random.random() * len(idxs)), len(idxs) - 1)]
        img, _, _, _, _, band, _ = ds.encode(j, flip=random.random() < 0.5)
        return img, band


def build_groups(root, spec):
    """spec = <数据集目录名>:<phase,phase>:<all|pipe|rebar>。返回 [(ds, [idx...])]，一个原图一组。"""
    name, phases, cat = spec.split(":")
    groups, n_img, n_box = {}, 0, 0
    for ph in phases.split(","):
        ds = tb.PreparedDataset(root / name, ph, "masks_band")
        for i, stem in enumerate(ds.stems):
            g = ds.gt[stem]
            if cat != "all" and g.get("category") != cat:
                continue
            groups.setdefault((name, g.get("item", stem)), (ds, []))[1].append(i)
            n_img += 1
    for ds, idxs in groups.values():
        n_box += len(ds.gt[ds.stems[idxs[0]]]["boxes"])
    out = [groups[k] for k in sorted(groups)]
    return out, {"spec": spec, "items": len(out), "images": n_img, "targets": n_box}


@torch.no_grad()
def eval_band(model, ds):
    """和 train_basic.export_and_attn 相同的 IoU 口径（56×56，阈值 0.5，全集合并），另给阈值无关的量。"""
    model.eval()
    P, B = [], []
    for s in range(0, len(ds), 32):
        items = [ds[i] for i in range(s, min(s + 32, len(ds)))]
        img = torch.stack([it[0] for it in items]).to(tb.device)
        with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
            a_logit = model(img)[3]
        P.append(torch.sigmoid(a_logit[:, 0].float()).cpu().numpy())
        B.append(np.stack([it[5][0].numpy() for it in items]) > 0.5)
    P, B = np.concatenate(P), np.concatenate(B)
    out = {"n_images": int(len(P)), "band_frac": float(B.mean())}
    ab = P > 0.5
    out["iou"] = float((ab & B).sum() / max((ab | B).sum(), 1))
    out["pred_frac"] = float(ab.mean())
    best = max(((float(((P > t) & B).sum() / max(((P > t) | B).sum(), 1)), t) for t in np.arange(0.05, 0.96, 0.05)))
    out["iou_best_thr"], out["best_thr"] = best[0], float(best[1])
    p, b = P.ravel(), B.ravel()
    order = np.argsort(-p, kind="stable")
    hit = b[order]
    prec = np.cumsum(hit) / (np.arange(len(hit)) + 1)
    out["pixel_ap"] = float(prec[hit].sum() / max(hit.sum(), 1))
    ins = [float(P[i][B[i]].mean()) for i in range(len(P)) if B[i].any()]
    outs = [float(P[i][~B[i]].mean()) for i in range(len(P)) if B[i].any()]
    out["gap"] = float(np.mean(ins) - np.mean(outs)) if ins else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--src", nargs="+", required=True, help="<数据集目录名>:<phases>:<all|pipe|rebar>，可多个（合并训练）")
    ap.add_argument("--eval", nargs="+", required=True, help="评估用的数据集目录名（ds2 各折）")
    ap.add_argument("--eval-phases", default="val")
    ap.add_argument("--root", default=str(Path.home() / "split_v2_mirror/experiments/revision/shared/datasets"))
    ap.add_argument("--init", default=None, help="预训练权重：只载入 down1–3 和 attn_head")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--fold-tag", default=None, help="run 目录名里的折号：f<k>_seed<s>")
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    root = Path(args.root)
    run_dir = Path(args.runs) / args.arm / (f"f{args.fold_tag}_seed{args.seed}" if args.fold_tag is not None else f"seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    tb.set_seed(args.seed)

    groups, src_info = [], []
    for spec in args.src:
        g, info = build_groups(root, spec)
        groups += g; src_info.append(info)
    evals = {(name, ph): tb.PreparedDataset(root / name, ph, "masks_band")
             for name in args.eval for ph in args.eval_phases.split(",")}
    print(f"run_dir={run_dir}\nsources={src_info}\neval={[(k, len(v)) for k, v in evals.items()]}", flush=True)

    gen = torch.Generator(); gen.manual_seed(args.seed)
    tl = DataLoader(BandOnly(groups), batch_size=tb.BATCH, shuffle=True, num_workers=args.workers,
                    pin_memory=True, persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, generator=gen)
    model = tb.build_model(True, "concat", args.seed)
    if args.init:
        sd = {k: v for k, v in torch.load(args.init, map_location=tb.device).items() if k.startswith(PRETRAINED_PREFIXES)}
        res = model.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys and len(sd) > 0, res
        print(f"init: loaded {len(sd)} tensors from {args.init}", flush=True)
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)

    def run_eval(ep):
        row = {"epoch": ep}
        for (name, ph), ds in evals.items():
            row[f"{name}/{ph}"] = eval_band(model, ds)
        return row

    curve = [run_eval(0)]
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for img, band in tl:
            img, band = img.to(tb.device, non_blocking=True), band.to(tb.device, non_blocking=True)
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                loss = tb.attn_loss_abs(model(img)[3], band)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if ep % args.eval_every == 0 or ep == args.epochs:
            curve.append(run_eval(ep)); curve[-1]["train_loss"] = tot / max(len(tl), 1)
            ious = [v["iou"] for k, v in curve[-1].items() if isinstance(v, dict)]
            print(f"  epoch {ep}/{args.epochs}  loss {tot / max(len(tl), 1):.4f}  eval IoU mean {np.mean(ious):.3f}", flush=True)
    torch.save(model.state_dict(), run_dir / "final.pth")
    json.dump({"arm": args.arm, "seed": args.seed, "fold_tag": args.fold_tag, "init": args.init, "sources": src_info,
               "epochs": args.epochs, "steps": args.epochs * len(tl), "train_minutes": (time.perf_counter() - t0) / 60,
               "curve": curve}, open(run_dir / "result.json", "w", encoding="utf-8"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
