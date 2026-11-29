"""实验 6：按 band 读特征（band 标注监督"该看哪里"）。

检测器 = 实验 1 的 baseline（三层 backbone + CenterNet 头，框中心格做决策，框由原回归头给出，没有 fit、没有后处理）。
在检测头之前加一个读取模块：每个 28×28 中心格预测 K = 9 个取样点（相对本格的偏移），到 f3（56×56）上取特征，
拼接后 1×1 卷积加回 bottleneck 特征（残差，最后的 BN 零初始化：训练开始时模型输出与 baseline 相同）。
标注只用来监督"取样点在哪"：

    --sup free    取样点不监督（只靠检测损失，相当于 deformable 读取）
    --sup box     监督到 GT 框内 3×3 网格（框标注能做的事）
    --sup boxarc  监督到由框反推的伪曲线（实验 0 的 box_to_curve：只用框标注、但知道目标是双曲线）
    --sup band    监督到 HBAT band 的中心线（本方法）
    --sup oracle  上限检查：训练和推理都直接给真实形状。每个格子用"最近 GT 的弧相对它自己中心格的偏移"，
                  平移不变，只告诉网络该找什么形状，不告诉它目标在哪个格子

除读取模块外，数据、顺序、翻转、初始化、损失、轮数、评估与 exp1 hbatbox_flipfix_none 相同（--workers 1 时可配对）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "exp1_basic"))
sys.path.insert(0, str(REV / "shared"))
sys.path.insert(0, str(REV.parents[1] / "tools" / "annotation"))
import hbat  # noqa: E402
import train_basic as tb  # noqa: E402
from evaluate import evaluate_run  # noqa: E402

IMG = 224
K = 9                    # 取样点数
SCALE = 32.0             # 偏移的单位（px）
C_RED = 32               # 取样前把 f3 降到的通道数
G = IMG // 8             # 中心格 28×28
SUPS = ("free", "box", "boxarc", "band", "oracle")
# 所有 arm 相同的初始取样点：过中心格的一条水平线 ±32 px，前 K 个是 dx、后 K 个是 dy（单位 SCALE）
INIT_OFF = np.concatenate([np.linspace(-1.0, 1.0, K), np.zeros(K)]).astype(np.float32)


# ───────────────────────── 几何 ─────────────────────────
def curve_y(dx, yv, s):
    a, b = hbat.hyperbola_ab(yv, s)
    return yv + a * (math.sqrt(1.0 + (dx / b) ** 2) - 1.0)


def arc_points(xv, yv, s, w):
    """中心线上 x 等距的 K 个点（从左到右），x 裁到图内。返回 (K, 2)。"""
    xs = np.linspace(max(0.0, xv - w), min(float(IMG), xv + w), K)
    ys = [min(max(curve_y(x - xv, yv, s), 0.0), float(IMG)) for x in xs]
    return np.stack([xs, ys], 1)


def box_curve(box):
    """由框反推的伪曲线参数（与 exp0/train_curve.box_to_curve 相同）。"""
    x1, y1, x2, y2 = box
    th = min(16.0, max(2.0, (y2 - y1) / 2.0))
    xv, yv, w = (x1 + x2) / 2.0, y1 + th / 2.0, max(1.0, (x2 - x1) / 2.0)
    y_edge = max(yv + 1.0, y2 - th / 2.0)
    a = max(1.0, abs(yv)); q = (y_edge - yv) / a + 1.0
    s = a * math.sqrt(max(q * q - 1.0, 1e-6)) / w
    return xv, yv, float(np.clip(s, 0.5, 10.0)), w


def box_grid(box):
    x1, y1, x2, y2 = box
    return np.array([(x1 + (x2 - x1) * fx, y1 + (y2 - y1) * fy) for fy in (1 / 6, 1 / 2, 5 / 6) for fx in (1 / 6, 1 / 2, 5 / 6)])


def cell_of(box):
    """框中心所在的检测格，与 tb.encode 相同（round，不是 floor）。格 (xi, yi) 对应像素 (8 xi, 8 yi)。"""
    fx, fy = (box[0] + box[2]) / 2.0 / 8.0, (box[1] + box[3]) / 2.0 / 8.0
    return int(np.clip(round(fx), 0, G - 1)), int(np.clip(round(fy), 0, G - 1))


def band_of_boxes(boxes, objs):
    """每个 GT 框对应的 HBAT 目标（band 推出的框与它 IoU > 0.9）；没有则 None。"""
    out, used = [None] * len(boxes), set()
    for o in objs:
        hb = hbat.hyperbola_to_bbox(o, (IMG, IMG))
        if hb is None:
            continue
        h = [hb["x1"], hb["y1"], hb["x1"] + hb["width"], hb["y1"] + hb["height"]]
        best, bj = 0.0, -1
        for j, b in enumerate(boxes):
            if j not in used:
                v = tb.box_iou(h, b)
                if v > best:
                    best, bj = v, j
        if best > 0.9:
            used.add(bj); out[bj] = o
    return out


class ReadDataset(tb.PreparedDataset):
    """tb.PreparedDataset，把 band 掩码那一项换成读取目标 aux：
    监督 arm：(2K + 1, G, G) = 目标偏移 + 有效格；oracle：(2K + 1, G, G) = 每格的给定偏移 + 0。"""

    def __init__(self, data_dir, phase, sup, annotations):
        super().__init__(data_dir, phase)
        assert (self.input_h, self.input_w) == (IMG, IMG)
        self.sup = sup
        self.objs = {}
        self.n_band = self.n_box = 0
        for stem in self.stems:
            g = self.gt[stem]
            assert (g["width"], g["height"]) == (IMG, IMG), (stem, g["width"], g["height"])
            key = g.get("band_key")
            objs = []
            for o in annotations.get(key, []) if key else []:
                o = hbat.normalize_obj(o)
                if hbat.has_band(o):
                    objs.append(hbat.cap_span_to_bottom(o, (IMG, IMG)))
            self.objs[stem] = band_of_boxes(g["boxes"], objs)
            self.n_band += sum(o is not None for o in self.objs[stem])
            self.n_box += len(g["boxes"])

    def points(self, box, obj, flip):
        """box 已经是翻转后的框；obj 是未翻转的标注。返回 (K, 2) 目标取样点。"""
        if self.sup == "box":
            return box_grid(box)
        if self.sup in ("band", "oracle") and obj is not None:
            p = arc_points(obj["x_vertex"], obj["y_vertex"], obj["slope"], obj["span"] / 2.0)
            if flip:
                p = p[::-1].copy(); p[:, 0] = IMG - p[:, 0]
            return p
        # boxarc；以及 band / oracle 里没有 band 参数的目标（6 / 222）
        return arc_points(*box_curve(box))

    def encode(self, idx, flip=False):
        img, hm, wh, off, peak, _, meta = super().encode(idx, flip=flip)
        stem = self.stems[idx]
        aux = np.zeros((2 * K + 1, G, G), np.float32)
        rel, centers = [], []
        for box, obj in zip(self.gt[stem]["boxes"], self.objs[stem]):
            if flip:
                box = [IMG - box[2], box[1], IMG - box[0], box[3]]
            xi, yi = cell_of(box)
            p = self.points(box, obj, flip)
            r = np.concatenate([(p[:, 0] - 8 * xi) / SCALE, (p[:, 1] - 8 * yi) / SCALE]).astype(np.float32)
            if self.sup == "oracle":
                rel.append(r); centers.append(((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0))
            elif self.sup != "free":
                aux[:2 * K, yi, xi] = r; aux[2 * K, yi, xi] = 1.0
        if self.sup == "oracle":
            if rel:
                yy, xx = np.mgrid[0:G, 0:G] * 8.0
                d = np.stack([(xx - cx) ** 2 + (yy - cy) ** 2 for cx, cy in centers])
                aux[:2 * K] = np.stack(rel)[d.argmin(0)].transpose(2, 0, 1)
            else:
                aux[:2 * K] = INIT_OFF[:, None, None]
        return img, hm, wh, off, peak, torch.from_numpy(aux), meta


# ───────────────────────── 模型 ─────────────────────────
def sample_points(f, px, py, stride):
    """在特征图 f (B, C, H, W) 上按像素坐标 px, py (B, N) 双线性取样，图外为 0。
    不用 F.grid_sample：它的反向在确定性模式下没有 CUDA 实现；gather 的反向有。返回 (B, C, N)。"""
    B, C, H, W = f.shape
    flat = f.reshape(B, C, H * W)
    u, v = px / stride - 0.5, py / stride - 0.5
    u0, v0 = torch.floor(u), torch.floor(v)
    tu, tv = u - u0, v - v0
    out = 0.0
    for du, wu in ((0, 1.0 - tu), (1, tu)):
        for dv, wv in ((0, 1.0 - tv), (1, tv)):
            ui, vi = (u0 + du).long(), (v0 + dv).long()
            inside = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            index = (vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1)).unsqueeze(1).expand(B, C, -1)
            out = out + torch.gather(flat, 2, index) * (wu * wv * inside).unsqueeze(1)
    return out


class BandRead(nn.Module):
    def __init__(self, mid=256, src=128, c=C_RED):
        super().__init__()
        self.reduce = nn.Sequential(nn.Conv2d(src, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.offset = nn.Sequential(nn.Conv2d(mid, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                    nn.Conv2d(64, 2 * K, 1))
        self.out = nn.Sequential(nn.Conv2d(c * K, mid, 1, bias=False), nn.BatchNorm2d(mid))
        nn.init.zeros_(self.offset[-1].weight)
        with torch.no_grad():
            self.offset[-1].bias.copy_(torch.from_numpy(INIT_OFF))
        nn.init.zeros_(self.out[1].weight)

    def forward(self, feat, f3, given=None):
        offs = (self.offset(feat) if given is None else given).float()
        B, _, H, W = offs.shape
        ys = torch.arange(H, device=offs.device, dtype=torch.float32).view(1, 1, H, 1) * 8.0
        xs = torch.arange(W, device=offs.device, dtype=torch.float32).view(1, 1, 1, W) * 8.0
        px = (xs + offs[:, :K] * SCALE).reshape(B, -1)
        py = (ys + offs[:, K:] * SCALE).reshape(B, -1)
        r = self.reduce(f3)
        s = sample_points(r.float(), px, py, 4.0)                    # (B, c, K*H*W)
        s = s.reshape(B, -1, K, H, W).reshape(B, -1, H, W).to(r.dtype)
        return feat + self.out(s), offs


class ReadNet(nn.Module):
    def __init__(self, base, read, oracle):
        super().__init__()
        self.base, self.read, self.oracle = base, read, oracle
        self.use_attn = False
        self.last_offsets = None

    def forward(self, x, aux=None):
        b = self.base
        _, x = b.down1(x); _, x = b.down2(x)
        f3, x = b.down3(x)
        feat = b.bottleneck(x)
        given = None
        if self.oracle:
            assert aux is not None, "oracle 需要给定偏移"
            given = aux[:, :2 * K].to(feat.device)
        feat, self.last_offsets = self.read(feat, f3, given)
        return b.heatmap_head(feat), torch.sigmoid(b.wh_head(feat)), b.offset_head(feat), None


def compute_loss(model, img, hm, wh, off, peak, aux, sup, lam):
    hm_logit, wh_p, off_p, _ = model(img, aux)
    det = tb.focal_loss_heatmap(hm_logit, hm, peak) + tb.masked_l1(wh_p, wh, peak) + tb.masked_l1(off_p, off, peak)
    if sup in ("free", "oracle"):
        read = torch.zeros((), device=img.device)
    else:
        tgt, msk = aux[:, :2 * K], aux[:, 2 * K:]
        read = F.smooth_l1_loss(model.last_offsets * msk, tgt * msk, beta=0.125, reduction="sum") / (msk.sum() * 2 * K + 1e-6)
    return det + lam * read, det.detach(), read.detach()


@torch.no_grad()
def where_it_looks(model, ds):
    """测试图上 GT 中心格的取样点落在哪（与点的顺序无关）：在该目标 band 内的比例、到中心线的中位距离（px）。"""
    model.eval()
    inside, dist = [], []
    for i in range(len(ds)):
        img, _, _, _, _, aux, meta = ds[i]
        model(img.unsqueeze(0).to(tb.device), aux.unsqueeze(0))
        offs = model.last_offsets[0].float().cpu().numpy()
        for box, obj in zip(ds.gt[meta["stem"]]["boxes"], ds.objs[meta["stem"]]):
            if obj is None:
                continue
            xi, yi = cell_of(box)
            px = 8 * xi + offs[:K, yi, xi] * SCALE
            py = 8 * yi + offs[K:, yi, xi] * SCALE
            m = np.asarray(hbat.band_mask(dict(obj, tail=0.0), (IMG, IMG))) > 127
            ix, iy = np.round(px - 0.5).astype(int), np.round(py - 0.5).astype(int)
            ok = (ix >= 0) & (ix < IMG) & (iy >= 0) & (iy < IMG)
            inside.append(float(np.mean([bool(ok[k]) and bool(m[iy[k], ix[k]]) for k in range(K)])))
            w = obj["span"] / 2.0
            xs = np.linspace(max(0.0, obj["x_vertex"] - w), min(float(IMG), obj["x_vertex"] + w), 400)
            line = np.stack([xs, [curve_y(x - obj["x_vertex"], obj["y_vertex"], obj["slope"]) for x in xs]], 1)
            pts = np.stack([px, py], 1)
            dist.extend(np.sqrt(((pts[:, None] - line[None]) ** 2).sum(-1)).min(1).tolist())
    return {"n_targets": len(inside), "frac_in_band": float(np.mean(inside)), "median_dist_px": float(np.median(dist))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--sup", required=True, choices=SUPS)
    ap.add_argument("--exp", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=tb.EPOCHS)
    ap.add_argument("--lam-read", type=float, default=1.0, help="取样点监督损失的权重")
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--fold-in-path", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    exp = args.exp or f"read_{args.sup}"
    data_dir = Path(args.data)
    manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
    dataset_name, fold = manifest.get("dataset", data_dir.name), manifest.get("fold", 0)
    run_dir = Path(args.runs) / dataset_name / exp / (f"f{fold}_seed{args.seed}" if args.fold_in_path else f"seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={tb.device}  run_dir={run_dir}", flush=True)

    tb.set_seed(args.seed)
    ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
    tr, va, te = (ReadDataset(data_dir, p, args.sup, ann) for p in ("train", "val", "test"))
    print(f"train {len(tr)}  val {len(va)}  test {len(te)}  sup={args.sup} lam_read={args.lam_read} K={K} epochs={args.epochs} "
          f"seed={args.seed} data={data_dir.name} | train band targets {tr.n_band}/{tr.n_box}", flush=True)
    pin = tb.device.type == "cuda"
    order_gen = torch.Generator(); order_gen.manual_seed(args.seed)
    train_view = tb.AugWrapper(tr)
    tl = DataLoader(train_view, batch_size=tb.BATCH, shuffle=True, num_workers=args.workers, pin_memory=pin,
                    persistent_workers=args.workers > 0, worker_init_fn=tb._worker_init, collate_fn=tb.collate, generator=order_gen)

    # 配对初始化：检测器与 baseline 逐参数相同；读取模块用 seed + 10000（各 arm 相同）
    base = tb.build_model(False, "concat", args.seed)
    fingerprint = tb.init_fingerprint(base)
    torch.manual_seed(args.seed + 10000)
    model = ReadNet(base, BandRead(), oracle=(args.sup == "oracle")).to(tb.device)
    print(f"paired init fingerprint (shared layers): {fingerprint}", flush=True)
    torch.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=tb.LR)
    n_params = sum(p.numel() for p in model.parameters())

    t0 = time.perf_counter()
    log_rows = []
    for ep in range(1, args.epochs + 1):
        model.train(); tot = det_tot = read_tot = 0.0
        for img, hm, wh, off, pk, aux, _ in tl:
            img, hm, wh, off, pk, aux = [t.to(tb.device, non_blocking=pin) for t in (img, hm, wh, off, pk, aux)]
            with torch.autocast(device_type=tb.device.type, dtype=torch.bfloat16, enabled=(tb.device.type == "cuda")):
                loss, det, read = compute_loss(model, img, hm, wh, off, pk, aux, args.sup, args.lam_read)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); det_tot += det.item(); read_tot += read.item()
        nb = max(len(tl), 1)
        log_rows.append({"epoch": ep, "loss": tot / nb, "det_loss": det_tot / nb, "read_loss": read_tot / nb})
        if ep % 10 == 0 or ep == args.epochs:
            print(f"  epoch {ep}/{args.epochs}  loss {tot / nb:.4f}  det {det_tot / nb:.4f}  read {read_tot / nb:.4f}", flush=True)
    train_minutes = (time.perf_counter() - t0) / 60
    torch.save(model.state_dict(), run_dir / "final.pth")
    with open(run_dir / "train_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0])); w.writeheader(); w.writerows(log_rows)

    tb.export_and_attn(model, va, run_dir / "preds_val.json", 0.001, 50)
    tb.export_and_attn(model, te, run_dir / "preds_test.json", 0.001, 50)
    looks = where_it_looks(model, te)

    info = dict(dataset=dataset_name, exp=exp, seed=args.seed, fold=fold, sup=args.sup, lam_read=args.lam_read, K=K, scale=SCALE,
                model="AttnBBoxNet baseline + BandRead (f3 sampling, residual into bottleneck)", pretrained=False,
                augment=True, flip="geometric", box_source=manifest.get("box_source"), data_dir=str(data_dir),
                init_fingerprint=fingerprint, epochs=args.epochs, batch=tb.BATCH, lr=tb.LR, amp="bfloat16",
                model_selection="last epoch", params_M=round(n_params / 1e6, 4), train_minutes=round(train_minutes, 2),
                torch=torch.__version__, looks_test=looks, args=vars(args))
    with open(run_dir / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    m = evaluate_run(run_dir, data_dir)
    t = m["test"]["at_selected"]
    print(f"[{dataset_name}/{exp}/seed{args.seed}] val conf {m['val']['selected_conf']:.2f} -> test F1 {t['F1']:.4f} "
          f"(P {t['P']:.3f} R {t['R']:.3f}) AP50 {m['test']['AP50']:.4f} | points in band {looks['frac_in_band']:.2f}, "
          f"median dist {looks['median_dist_px']:.1f} px | {n_params / 1e6:.3f} M params, {train_minutes:.1f} min", flush=True)


if __name__ == "__main__":
    main()
