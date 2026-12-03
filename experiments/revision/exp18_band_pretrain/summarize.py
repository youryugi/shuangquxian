"""汇总门槛实验：runs/<arm>/.../result.json → results/gate.md。

零样本臂：每个 seed 在 ds2 五折验证集上各算一个 IoU，先对折平均、再对 seed 平均。
域内臂：每个 (折, seed) 一个 run，同样先对折平均；和 in_ds2 按 seed 配对比较。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEYS = ["iou", "iou_best_thr", "pixel_ap", "gap", "pred_frac"]


def load(arm):
    out = {}
    for f in sorted((HERE / "runs" / arm).glob("*/result.json")):
        r = json.load(open(f, encoding="utf-8"))
        out[(r["fold_tag"], r["seed"])] = r
    return out


def per_seed(runs, phase, key, epoch=-1):
    """{seed: 对折（零样本：对 5 个评估集）平均后的值}"""
    acc = {}
    for (fold, seed), r in runs.items():
        row = r["curve"][epoch]
        vals = [v[key] for k, v in row.items() if isinstance(v, dict) and k.endswith("/" + phase)]
        acc.setdefault(seed, []).extend(vals)
    return {s: float(np.mean(v)) for s, v in sorted(acc.items())}


def fmt(d):
    v = np.array(list(d.values()))
    return f"{v.mean():.3f}（{v.min():.3f}–{v.max():.3f}）" if len(v) else "—"


def main():
    L = ["# 门槛实验结果（自动生成：summarize.py）", ""]
    zs = {a: load(a) for a in ["zs_pipe", "zs_all", "zs_rebar", "zs_old"]}
    ind = {a: load(a) for a in ["in_ds2", "ft_pipe", "ft_all", "ft_old", "joint_pipe"]}

    L += ["## 零样本：只在 ds1 上训练 band，测 ds2 验证集（5 折验证集的平均；括号 = seed 间最小–最大）", "",
          "| 训练来源 | 原图 / 目标 | seeds | IoU@0.5 | 最佳阈值下 IoU | 像素 AP | 带内外均值差 | 预测为带的像素比例 |", "|---|---|---|---|---|---|---|---|"]
    for a, runs in zs.items():
        if not runs:
            continue
        info = next(iter(runs.values()))["sources"][0]
        L.append(f"| {a} | {info['items']} / {info['targets']} | {len(runs)} | " + " | ".join(fmt(per_seed(runs, 'val', k)) for k in KEYS) + " |")
    any_zs = next((r for r in zs.values() if r), None)
    if any_zs:
        L.append("| 随机初始化（第 0 轮） | — | " + f"{len(any_zs)} | " + " | ".join(fmt(per_seed(any_zs, 'val', k, 0)) for k in KEYS) + " |")
        band_frac = np.mean([v["band_frac"] for r in any_zs.values() for k, v in r["curve"][0].items() if isinstance(v, dict)])
        L += ["", f"ds2 验证集里真实带占像素的比例：{band_frac:.3f}。"]
    L += ["", "零样本 IoU@0.5 随训练轮数：", "", "| 来源 | " + " | ".join(str(e) for e in range(0, 121, 20)) + " |", "|---|" + "---|" * 7]
    for a, runs in zs.items():
        if runs:
            n = len(next(iter(runs.values()))["curve"])
            L.append(f"| {a} | " + " | ".join(f"{np.mean(list(per_seed(runs, 'val', 'iou', i).values())):.3f}" for i in range(n)) + " |")

    base = ind["in_ds2"]
    if base:
        L += ["", "## 域内：ds2 训练集只算 band 损失 → 同折验证集（先对 5 折平均；括号 = seed 间最小–最大）", "",
              "| 臂 | runs | 验证 IoU@0.5 | 验证 最佳阈值 IoU | 验证 像素 AP | 训练集 IoU@0.5 | 对 in_ds2 的验证 IoU 差（按 seed 配对） | 胜 / 负 |", "|---|---|---|---|---|---|---|---|"]
        b = per_seed(base, "val", "iou")
        for a, runs in ind.items():
            if not runs:
                continue
            v = per_seed(runs, "val", "iou")
            common = [s for s in v if s in b]
            d = np.array([v[s] - b[s] for s in common])
            diff = "—" if a == "in_ds2" or not len(d) else f"{d.mean():+.3f}（{d.min():+.3f} – {d.max():+.3f}）"
            wl = "—" if a == "in_ds2" or not len(d) else f"{int((d > 0).sum())} / {int((d < 0).sum())}"
            L.append(f"| {a} | {len(runs)} | {fmt(v)} | {fmt(per_seed(runs, 'val', 'iou_best_thr'))} | {fmt(per_seed(runs, 'val', 'pixel_ap'))} | "
                     f"{fmt(per_seed(runs, 'train', 'iou'))} | {diff} | {wl} |")
        L += ["", "验证 IoU@0.5 随轮数（域内各臂）：", "", "| 臂 | " + " | ".join(str(e) for e in range(0, 121, 20)) + " |", "|---|" + "---|" * 7]
        for a, runs in ind.items():
            if runs:
                n = len(next(iter(runs.values()))["curve"])
                L.append(f"| {a} | " + " | ".join(f"{np.mean(list(per_seed(runs, 'val', 'iou', i).values())):.3f}" for i in range(n)) + " |")
        # 每折
        L += ["", "每折的验证 IoU@0.5（对 seed 平均）：", "", "| 臂 | f0 | f1 | f2 | f3 | f4 |", "|---|---|---|---|---|---|"]
        for a, runs in {**ind, "zs_pipe": zs["zs_pipe"]}.items():
            if not runs:
                continue
            cells = []
            for k in "01234":
                vals = []
                for (fold, seed), r in runs.items():
                    row = r["curve"][-1]
                    if fold is None:
                        vals += [v["iou"] for kk, v in row.items() if isinstance(v, dict) and kk.startswith(f"ds2_f{k}_") and kk.endswith("/val")]
                    elif fold == k:
                        vals += [v["iou"] for kk, v in row.items() if isinstance(v, dict) and kk.endswith("/val")]
                cells.append(f"{np.mean(vals):.3f}" if vals else "—")
            L.append(f"| {a} | " + " | ".join(cells) + " |")

    # 参照：exp12（v2 划分）联合训练（检测 + band）的 band 臂记录的验证 / 测试 IoU
    ref = Path.home() / "split_v2_mirror/experiments/revision/exp12_split_v2/runs/ds2/c_off_band"
    rows = [json.load(open(f, encoding="utf-8")) for f in sorted(ref.glob("f*_seed*/run_info.json"))]
    if rows:
        keys = sorted({k for r in rows for k in r if "attn" in k})
        L += ["", f"参照：exp12 `c_off_band`（检测 + band 联合训练，{len(rows)} 个 run）run_info 里的 attention 统计：", ""]
        for k in keys:
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals and isinstance(vals[0], dict):
                for kk in vals[0]:
                    vv = [v[kk] for v in vals if v.get(kk) is not None]
                    L.append(f"- {k}.{kk}：{np.mean(vv):.3f}")
            elif vals and isinstance(vals[0], (int, float)):
                L.append(f"- {k}：{np.mean(vals):.3f}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "gate.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
