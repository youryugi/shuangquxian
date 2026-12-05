"""实验 14：训练时把拟合定框接进网络（fit_layer.py），拟合损失经过它训练 band 和 wh 头。

网络、数据、正样本、初始化、数据顺序与实验 9 的 train_nl.py --method off 相同（实验 12 的 c_off_band / c_off_boxmask 用的就是它）；
只在第 WARM 轮之后多一项拟合损失：

    总损失 = 检测损失 + λ_att × band 的 BCE + Dice + λ_fit(epoch) × 拟合损失
    λ_fit(epoch) = 0（epoch ≤ 60），60–80 轮线性升到 --lam-fit，之后不变（共 120 轮）
    拟合损失 = 每个真值目标的正样本格上，wh / offset 头解码出的框作种子 → 拟合框 → 与种子框合并（--merge，默认 union）→ 1 − GIoU(合并框, 真值框)

    --arm band      注意力头用 band 监督（本实验的方法，fl_band）
    --arm boxmask   注意力头用填实的框监督，拟合层同样接在它后面（fl_boxmask，对照）
    --lam-fit 0     与 train_nl.py --method off 逐位相同（开跑前检查 1）
    --check-from <final.pth>   检查 4：从训练好的模型出发，在一个 batch 上只降拟合损失，看能不能降、有没有 NaN，记录耗时和显存

拟合层在 float32 下算（不走混合精度）。band 阈值 --t（默认 0.7 = v1 上 Round 18 选中的值）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
for p in ("exp1_basic", "shared", "exp6_band_read", "exp7_band_positive", "exp8_fusion_path", "exp9_band_guided_nl"):
    sys.path.insert(0, str(REV / p))
sys.path.insert(0, str(HERE))
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
import train_pos as tp  # noqa: E402
import fit_hyperbola as fh  # noqa: E402
import fit_layer as fl  # noqa: E402
from evaluate import evaluate_run  # noqa: E402
from train_path import export_and_cache  # noqa: E402

WARM, RAMP_END = 60, 80


def lam_fit_at(ep, lam):
    if ep <= WARM:
        return 0.0
    return lam * min(1.0, (ep - WARM) / (RAMP_END - WARM))


def check_from(model, tl, args, pos_clip, out):
    """检查 4：一个 batch，只降拟合损失 50 步。"""
    model.load_state_dict(torch.load(args.check_from, map_location=tb.device))
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    img, hm, wh, off, weight, band, _ = next(iter(tl))
    img, wh, off, weight = [t.to(tb.device) for t in (img, wh, off, weight)]
    rows = []
    torch.cuda.reset_peak_memory_stats()
    for step in range(50):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
            _, wh_p, off_p, a_logit = model(img)
        loss, st = fl.fit_loss(a_logit, wh_p, off_p, wh, off, weight, args.t, pos_clip, args.merge)
        opt.zero_grad(); loss.backward()
        gfin = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
        torch.cuda.synchronize()
        rows.append({"step": step, "fit_loss": float(loss), "grad_finite": gfin, "sec": time.perf_counter() - t0, **st})
        if step % 10 == 0 or step == 49:
            print(rows[-1], flush=True)
    rows[-1]["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
    json.dump(rows, open(out, "w"), indent=1)
    print(f"fit loss {rows[0]['fit_loss']:.4f} -> {rows[-1]['fit_loss']:.4f}, all grads finite {all(r['grad_finite'] for r in rows)}, "
          f"{sum(r['sec'] for r in rows) / len(rows):.3f} s/step, peak {rows[-1]['peak_mem_MB']:.0f} MB", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", required=True, choices=("band", "boxmask"))
    ap.add_argument("--pos", required=True, choices=("center", "boxtop"))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--lam-fit", type=float, default=1.0)
    ap.add_argument("--t", type=float, default=0.7, help="拟合层里 band 的阈值")
    ap.add_argument("--merge", default="union", choices=("union", "blend", "replace"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--copy-sampling", default="all", choices=["all", "one"])
    ap.add_argument("--check-from", default=None)
    args = ap.parse_args()
    assert args.input_size == 224

    exp = args.exp or f"{'c' if args.pos == 'center' else 't'}_fl_{args.arm}"
    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    fh.configure_slopes("ds2" if dataset_name == "ds2" else "ds1")
    tag = f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}"
    run_dir = Path(args.runs) / dataset_name / exp / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.runs) / "cache" / exp / tag
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    # ── 以下到优化器为止与 train_nl.py --method off 相同 ──
    tb.set_seed(args.seed)
    mask_dir = "masks_box" if args.arm == "boxmask" else "masks_band"
    plain = dataset_name != "ds2"
    if plain:
        assert args.pos == "center"
        tr, va, te = (tb.PreparedDataset(data_dir, p, mask_dir) for p in ("train", "val", "test"))
    else:
        ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
        tr, va, te = (nl.AffDataset(data_dir, p, args.pos, ann, mask_dir) for p in ("train", "val", "test"))
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    train_view = tb.OneCopyWrapper(tr, True) if args.copy_sampling == "one" else tb.AugWrapper(tr)
    tl = DataLoader(train_view, batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)
    model = nl.build("off", args.arm, args.seed)
    fingerprint = tb.init_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    pos_clip = 0.5 if args.pos == "center" else float(tp.G)      # 种子框的解码与推理相同：框中心 offset 截到 ±0.5，框反推顶点截到 ±28 格

    if args.check_from:
        check_from(model, tl, args, pos_clip, run_dir / "check4.json")
        return

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = fit_tot = 0.0
        lam_fit = lam_fit_at(ep, args.lam_fit)
        agg = {"n_fit": 0, "n_skip": 0, "mass": [], "giou_seed": [], "giou_merged": []}
        te0 = time.perf_counter()
        for img, hm, wh, off, weight, band, _ in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                hm_logit, wh_p, off_p, a_logit = model(img, band)
                loss = tp.focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
                loss = loss + args.lam_att * tb.attn_loss_abs(a_logit, band)
            if lam_fit > 0:
                lf, st = fl.fit_loss(a_logit, wh_p, off_p, wh, off, weight, args.t, pos_clip, args.merge)
                loss = loss + lam_fit * lf
                fit_tot += float(lf)
                agg["n_fit"] += st["n_fit"]; agg["n_skip"] += st["n_skip"]
                for k in ("mass", "giou_seed", "giou_merged"):
                    if st[k] is not None:
                        agg[k].append(st[k])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        nb = max(len(tl), 1)
        mean = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
        log_rows.append({"epoch": ep, "loss": tot / nb, "lam_fit": lam_fit, "fit_loss": fit_tot / nb, "n_fit": agg["n_fit"], "n_skip": agg["n_skip"],
                         "top_mass": mean(agg["mass"]), "giou_seed": mean(agg["giou_seed"]), "giou_merged": mean(agg["giou_merged"]),
                         "sec": round(time.perf_counter() - te0, 2)})
        if ep % 20 == 0 or ep == args.epochs or ep == WARM + 1:
            print(f"  epoch {ep}/{args.epochs}  " + "  ".join(f"{k} {v}" for k, v in log_rows[-1].items() if k != "epoch"), flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)
    model.eval()
    iou = {p: export_and_cache(model, ds, run_dir, cache, p, args.pos if not plain else "center") for p, ds in (("val", va), ("test", te))}
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, method="fl", arm=args.arm, pos=args.pos, mode="abs", mask_dir=mask_dir,
                lam_att=args.lam_att, lam_fit=args.lam_fit, fit_t=args.t, fit_merge=args.merge, warm=WARM, ramp_end=RAMP_END,
                tau=fl.TAU, topk=fl.TOPK, sharp=fl.SHARP, params_M=round(n_params / 1e6, 4),
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16 (fit layer float32)", augment=True, flip="geometric", model_selection="last epoch",
                train_minutes=round(train_minutes, 2), peak_mem_MB=round(torch.cuda.max_memory_allocated() / 2 ** 20) if pin else None,
                torch=torch.__version__, gpu=torch.cuda.get_device_name() if pin else None, attn_band_iou=iou, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | band IoU {iou['test']} | {n_params / 1e6:.3f} M, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
