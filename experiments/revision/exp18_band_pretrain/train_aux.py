"""实验 18 第 2–4 轮：注意力监督专用的辅助 batch。

检测 batch 与实验 12 的 `c_off_{none,band,boxmask}`（exp9 train_nl.py --method off --pos center）逐样本相同：
同样的模型、初始化、数据顺序、翻转、损失。每一步多取一批辅助样本（aux_data.AuxBand），只取注意力图、只算注意力损失。

    loss = 检测损失 + λ · 注意力损失（检测 batch） + λ_aux · 注意力损失（辅助 batch）

    --aux none            不加辅助 batch：与 c_off_<arm> 逐位相同（回归检查；也用来在新 seed 上跑参照臂）
    --aux ds1|aug|both    辅助样本的来源（见 aux_data.py）
    --aux-lam 0           辅助 batch 只前向、不算损失：BatchNorm 统计量的对照
    --arm band|boxmask    检测 batch 和辅助 batch 的监督掩码一起换；none = 无 attention（只配 --aux none）
    --aux-bn update       第 2 轮：辅助 batch 单独前向，BatchNorm 的滑动统计量照常更新（被辅助 batch 的分布拉偏）
    --aux-bn freeze       第 3 轮：辅助 batch 单独前向，用它自己的 batch 统计量，但不更新滑动统计量（momentum = 0）
    --aux-bn joint        第 3 轮：辅助样本和检测样本拼成一个 batch 一起前向（BatchNorm 统计量混在一起，同门槛实验的合并训练）

    python train_aux.py --data <ds2_f0_s100_hbatbox> --arm band --aux both --aux-bn freeze --seed 0 --fold-in-path --runs runs_aux
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
import train_basic as tb  # noqa: E402
import train_pos as tp  # noqa: E402
import train_nl as tn  # noqa: E402
from evaluate import evaluate_run  # noqa: E402
from train_path import export_and_cache  # noqa: E402

import aux_data  # noqa: E402

BN_TAG = {"update": "", "freeze": "f", "joint": "j"}


def exp_name(arm, aux, aux_lam, aux_bn):
    if aux == "none":
        return f"c_off_{arm}"
    return f"c_aux{BN_TAG[aux_bn]}_{aux}{'0' if aux_lam == 0 else ''}_{arm}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True, choices=("none", "band", "boxmask"))
    ap.add_argument("--aux", required=True, choices=("none", "ds1", "aug", "both"))
    ap.add_argument("--aux-lam", type=float, default=None, help="辅助 batch 的注意力损失权重；默认 = --lam-att，0 = 只前向")
    ap.add_argument("--aux-bn", default="update", choices=tuple(BN_TAG))
    ap.add_argument("--ds1", default=str(REV / "shared" / "datasets" / "ds1_f0_s100_hbatbox"))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs_aux"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--aux-workers", type=int, default=2)
    args = ap.parse_args()
    aux_lam = args.lam_att if args.aux_lam is None else args.aux_lam
    assert args.arm != "none" or args.aux == "none", "无 attention 的臂没有注意力图，不能加辅助 batch"

    exp = args.exp or exp_name(args.arm, args.aux, aux_lam, args.aux_bn)
    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    assert dataset_name == "ds2", "辅助 batch 只在数据集 2 上做"
    tag = f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}"
    run_dir = Path(args.runs) / dataset_name / exp / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.runs) / "cache" / exp / tag
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    tb.set_seed(args.seed)
    mask_dir = "masks_box" if args.arm == "boxmask" else "masks_band"
    ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
    tr, va, te = (tn.AffDataset(data_dir, p, "center", ann, mask_dir) for p in ("train", "val", "test"))
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    tl = DataLoader(tb.AugWrapper(tr), batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)

    aux_iter, aux_desc = None, None
    if args.aux != "none":
        n_aux = args.epochs * len(tl) * tb.BATCH
        aux_ds = aux_data.AuxBand(args.aux, args.arm, data_dir, args.seed, n_aux, args.ds1)
        aux_desc = aux_ds.describe()
        print(f"aux: {aux_desc}  λ_aux={aux_lam}  bn={args.aux_bn}", flush=True)
        aux_gen = torch.Generator(); aux_gen.manual_seed(args.seed + 18000)     # 不动全局随机数：检测 batch 的顺序和翻转不变
        aux_iter = iter(DataLoader(aux_ds, batch_size=tb.BATCH, shuffle=False, num_workers=args.aux_workers, pin_memory=pin,
                                   generator=aux_gen, drop_last=True))

    model = tn.build("off", args.arm, args.seed)
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    bn_momentum = [m.momentum for m in bns]
    fingerprint = tb.init_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = aux_tot = 0.0
        for img, hm, wh, off, weight, band, metas in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            if aux_iter is not None:
                aimg, aband = next(aux_iter)
                aimg, aband = aimg.to(tb.device, non_blocking=pin), aband.to(tb.device, non_blocking=pin)
            joint = aux_iter is not None and args.aux_bn == "joint"
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                n = img.shape[0]
                hm_logit, wh_p, off_p, a_logit = model(torch.cat([img, aimg]) if joint else img)
                loss = (tp.focal_weighted(hm_logit[:n], hm, weight) + tb.masked_l1(wh_p[:n], wh, weight)
                        + tb.masked_l1(off_p[:n], off, weight))
                if model.use_attn:
                    loss = loss + args.lam_att * tb.attn_loss_abs(a_logit[:n], band)
                if aux_iter is not None:
                    if joint:
                        a_aux = a_logit[n:]
                    else:
                        if args.aux_bn == "freeze":
                            for m in bns:
                                m.momentum = 0.0
                        a_aux = model(aimg)[3]
                        for m, mom in zip(bns, bn_momentum):
                            m.momentum = mom
                    aux = tb.attn_loss_abs(a_aux, aband)
                    loss = loss + aux_lam * aux
                    aux_tot += aux.item()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        nb = max(len(tl), 1)
        log_rows.append({"epoch": ep, "loss": tot / nb, "aux_att_loss": aux_tot / nb})
        if ep % 20 == 0 or ep == args.epochs:
            print(f"  epoch {ep}/{args.epochs}  loss {tot / nb:.4f}  aux att {aux_tot / nb:.4f}", flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)
    model.oracle = False
    iou = {p: export_and_cache(model, ds, run_dir, cache, p, "center") for p, ds in (("val", va), ("test", te))}
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, method="off", arm=args.arm, pos="center",
                aux=args.aux, aux_lam=aux_lam if args.aux != "none" else None, aux_bn=args.aux_bn if args.aux != "none" else None,
                aux_desc=aux_desc, mode="abs" if model.use_attn else "none", mask_dir=mask_dir,
                lam_att=args.lam_att if model.use_attn else None, params_M=round(n_params / 1e6, 4),
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16", augment=True, flip="geometric", model_selection="last epoch",
                train_minutes=round(train_minutes, 2), torch=torch.__version__, attn_band_iou=iou, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | band IoU {iou} | {n_params / 1e6:.3f} M, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
