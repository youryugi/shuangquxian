"""实验 15：让网络真正使用 band 注意力的方法（插件式训练脚本）。

    python train_ba.py --data <ds2_f0_s100_hbatbox | ds1old_f0_s100_hbatbox> --method <methods/ 下的名字> --arm band|boxmask|unsup|none --seed 0

数据、正样本（框中心）、配对初始化、数据顺序、损失、导出与实验 12 / 13 相同（--workers 1）；
methods/orig.py 的 band / boxmask / none arm 与实验 12 的 c_off_band / c_off_boxmask / c_off_none 逐位相同。
训练完除了常规的 preds_val / preds_test，还对有注意力的 arm 做推理消融（同一权重，只在推理时换注意力图）：
  <exp>__uniform   注意力图换成每张图的空间均值（去掉位置信息）
  <exp>__gt        注意力图换成真实掩码（band arm 给真实 band，boxmask arm 给真实框；unsup 不做）
写在同一个 runs/<数据集>/ 下，按普通实验汇总。方法插件的约定见 ba_common.py。
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ba_common as bc  # noqa: E402  （会把 exp1_basic 等加进 sys.path）
import train_basic as tb  # noqa: E402
import train_nl as nl  # noqa: E402
import train_pos as tp  # noqa: E402
from evaluate import evaluate_run  # noqa: E402
from train_path import export_and_cache  # noqa: E402

FEED_ARMS = ("xfband", "insband", "xfbox", "insbox")     # 实验 17 第 5 轮：把存好的预测图当输入喂给模型（xf = 交叉拟合，ins = 样本内）
ARMS = ("band", "boxmask", "unsup", "none", "boxarc") + FEED_ARMS


def parse_opts(items):
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        out[k] = v
    return out


@torch.no_grad()
def export_override(model, ds, run_dir, phase, mode):
    model.eval()
    model.attn_override = mode
    preds = {}
    for i in range(len(ds)):
        img, *_, band, meta = ds[i]
        b = band[:1].unsqueeze(0).to(tb.device) if mode == "gt" else None
        preds[meta["stem"]], _ = tb.predict(model, img.unsqueeze(0), meta, 0.001, 50, b)
    model.attn_override = None
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / f"preds_{phase}.json", "w", encoding="utf-8") as f:
        json.dump(preds, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--pos", default="center", choices=("center",))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--lam-att", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--copy-sampling", default="all", choices=["all", "one"])
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--opt", nargs="*", default=[], help="方法超参数 key=value（只用于冒烟测试；正式 run 用 OPTS 的默认值）")
    ap.add_argument("--no-ablation", action="store_true")
    args = ap.parse_args()
    assert args.input_size == 224

    M = importlib.import_module(f"methods.{args.method}")
    assert args.arm in M.ARMS, f"{args.method} 不支持 arm {args.arm}（支持 {M.ARMS}）"
    if hasattr(M, "OPTS"):
        M.OPTS.update(parse_opts(args.opt))

    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    pre = "c_" if dataset_name == "ds2" else ("d1old_" if dataset_name == "ds1old" else f"{dataset_name}_")
    exp = args.exp or f"{pre}ba_{args.method}_{args.arm}"
    tag = f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}"
    run_dir = Path(args.runs) / dataset_name / exp / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(args.runs) / "cache" / exp / tag
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    tb.set_seed(args.seed)
    # boxarc（实验 16 补充）= 由框反推的伪 band（exp16_version_a/make_boxarc_masks.py 生成 masks_boxarc/）
    mask_dir = {"boxmask": "masks_box", "boxarc": "masks_boxarc"}.get(args.arm, "masks_band")
    feeds = args.arm in FEED_ARMS
    if feeds:
        mask_dir = f"masks_{args.arm}_s{args.seed}"      # exp17_attention_box/xfit17.py 生成，每个 seed 一套
    supervised = args.arm in ("band", "boxmask", "boxarc")
    plain = dataset_name != "ds2"
    if plain:
        tr, va, te = (tb.PreparedDataset(data_dir, p, mask_dir) for p in ("train", "val", "test"))
    else:
        ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
        tr, va, te = (nl.AffDataset(data_dir, p, args.pos, ann, mask_dir) for p in ("train", "val", "test"))
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    train_view = tb.OneCopyWrapper(tr, True) if args.copy_sampling == "one" else tb.AugWrapper(tr)
    tl = DataLoader(train_view, batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)

    model = M.build(args.arm, args.seed)
    model.attn_override = None
    fingerprint = tb.init_fingerprint(model)
    n_params = sum(p.numel() for p in model.parameters())
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    extra = getattr(M, "extra_loss", None)

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train()
        model.epoch_frac = (ep - 1) / args.epochs
        tot, parts, nb = 0.0, {}, 0
        for img, hm, wh, off, weight, band, metas in tl:
            img, hm, wh, off, weight, band = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, weight, band)]
            if not supervised and not feeds:
                band = torch.zeros_like(band)          # unsup / none：网络和额外损失都拿不到任何掩码
            model.aux = {}
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                hm_logit, wh_p, off_p, a_logit = model(img, band)
                loss = tp.focal_weighted(hm_logit, hm, weight) + tb.masked_l1(wh_p, wh, weight) + tb.masked_l1(off_p, off, weight)
                if supervised and a_logit is not None:
                    loss = loss + args.lam_att * tb.attn_loss_abs(a_logit, band)
            if extra is not None:
                xl, info = extra(model, bc.Batch(img, hm, wh, off, weight, band, list(metas)), args.arm)
                loss = loss + xl
                for k, v in info.items():
                    parts[k] = parts.get(k, 0.0) + float(v)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        row = {"epoch": ep, "loss": tot / max(nb, 1), **{k: v / max(nb, 1) for k, v in parts.items()}}
        log_rows.append(row)
        if ep % 20 == 0 or ep == args.epochs:
            print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    keys = sorted({k for r in log_rows for k in r}, key=lambda k: (k != "epoch", k != "loss", k))
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(log_rows)

    model.eval(); model.aux = {}
    iou = {p: export_and_cache(model, ds, run_dir, cache, p, "center") for p, ds in (("val", va), ("test", te))}
    has_map = getattr(model, "use_attn", False) and args.arm != "none"
    abl = []
    if has_map and not args.no_ablation:
        for mode in ("uniform",) + (("gt",) if supervised else ()):
            d = Path(args.runs) / dataset_name / f"{exp}__{mode}" / tag
            for p, ds in (("val", va), ("test", te)):
                export_override(model, ds, d, p, mode)
            mm = evaluate_run(d, data_dir)
            abl.append(f"{mode} F1 {mm['test']['at_selected']['F1']:.4f}")
    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, method=args.method, arm=args.arm, pos=args.pos,
                opts=getattr(M, "OPTS", None), lam_att=args.lam_att if supervised else None, params_M=round(n_params / 1e6, 4),
                box_source=manifest.get("box_source"), data_dir=str(data_dir), init_fingerprint=fingerprint, epochs=args.epochs,
                batch=tb.BATCH, lr=tb.LR, amp="bfloat16", augment=True, flip="geometric", model_selection="last epoch",
                train_minutes=round(train_minutes, 2), torch=torch.__version__, attn_band_iou=iou, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | {' | '.join(abl)} | band IoU {iou['test']} | "
          f"{n_params / 1e6:.3f} M, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
