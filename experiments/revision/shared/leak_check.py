"""划分泄露的影响（2026-11-30）：把"在训练 / 验证集里有内容重叠的图"的测试图去掉，重新评估已有的 run（不重训）。

重叠图来自 tools/splits/check_overlap.py（data/splits/overlap_audit.json），逐对看图确认：
  数据集 1：12 对全部是同一测线的部分重叠窗口；
  数据集 2：小块相关 >= 0.85 的 18 对是同一场景（窗口平移）；0.63–0.71 的 4 对只是水平地层相似，内容不同，不算。
阈值仍在完整的合并验证集上选；测试集去掉受影响的原图。

    python leak_check.py      # → leak_check.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent
REPO = REV.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REV / "exp1_basic"))
import evaluate as ev  # noqa: E402
from aggregate_cv import paired  # noqa: E402

AUDIT = json.load(open(REPO / "data/splits/overlap_audit.json", encoding="utf-8"))
CONFIRM = {"ds1": 0.0, "ds2": 0.85}       # 看图确认后的下限
SPLITS = {"ds1": "dataset1_roboflow.json", "ds2": "dataset2_mendeley.json"}


def affected(ds):
    """每折：测试集里与训练 / 验证集有确认重叠的原图。"""
    sp = json.load(open(REPO / "data/splits" / SPLITS[ds], encoding="utf-8"))
    pairs = [(p["a"], p["b"]) for p in AUDIT[ds]["flagged"] if p["tile_median"] >= CONFIRM[ds]]
    out = {}
    for f, fo in enumerate(sp["folds"]):
        te = {i for g in fo["test"] for i in sp["groups"][g]}
        other = {i for g in fo["val"] + fo["train_pool"] for i in sp["groups"][g]}
        out[f] = {a for a, b in pairs if a in te and b in other} | {b for a, b in pairs if b in te and a in other}
    return out, len(pairs)


def metrics(root, data, seed, drop, cat=None):
    sv, tv, nv, st, tt, nt = [], [], 0, [], [], 0
    for f in range(5):
        g = json.load(open(REV / "shared" / "datasets" / data.format(f=f) / "gt_boxes.json", encoding="utf-8"))
        rd = root / f"f{f}_seed{seed}"
        a, b, n = ev.collect(json.load(open(rd / "preds_val.json")), g["val"]); sv.append(a); tv.append(b); nv += n
        keep = {s: r for s, r in g["test"].items() if r["item"] not in drop.get(f, set()) and (cat is None or r.get("category") == cat)}
        a, b, n = ev.collect(json.load(open(rd / "preds_test.json")), keep); st.append(a); tt.append(b); nt += n
    conf, _ = ev.select_conf(np.concatenate(sv), np.concatenate(tv), nv)
    st, tt = np.concatenate(st), np.concatenate(tt)
    return {"F1": ev.prf_at(st, tt, nt, conf)["F1"], "AP50": float(ev.ap50(st, tt, nt)), "n": nt}


E1, E7, E9, E11 = REV / "exp1_basic/runs_cv", REV / "exp7_band_positive/runs/ds2", REV / "exp9_band_guided_nl/runs", REV / "exp11_ds1_old_annotation/runs/ds1old"
SETS = [
    ("数据集 2（主数据集）", "ds2", "ds2_f{f}_s100_hbatbox", None, [
        ("无 attention", E1 / "ds2/hbatbox_flipfix_none"),
        ("原 band 融合", E1 / "ds2/hbatbox_flipfix_abs"),
        ("box-mask 融合 + Voronoi（box-mask 最好做法）", E1 / "ds2/hbatbox_flipfix_boxmask_bandbox_nms"),
        ("box-mask 融合 + fit", E1 / "ds2/hbatbox_flipfix_boxmask_fitbox"),
        ("原 band 融合 + fit（现主方法）", E1 / "ds2/hbatbox_flipfix_abs_fitbox"),
        ("band 配 Non-local", E9 / "ds2/c_bias_band"),
        ("band 配 Non-local + fit", E9 / "ds2/c_bias_band_fitbox"),
        ("框反推顶点正样本，无 attention", E7 / "pos_boxtop"),
        ("框反推顶点正样本，band 融合 + fit", E7 / "pos_boxtop_abs_fitbox"),
        ("框反推顶点正样本，band 配 Non-local + fit", E9 / "ds2/t_bias_band_fitbox")],
     [(0, 4), (3, 4), (2, 4), (0, 5), (0, 6), (4, 6), (7, 8), (7, 9), (8, 9)]),
    ("数据集 1，新标注，pipe", "ds1", "ds1_f{f}_s100_hbatbox", "pipe", [
        ("无 attention", E1 / "ds1/d1_s224_none"),
        ("box-mask 融合 + Voronoi", E1 / "ds1/d1_s224_boxmask_bandbox_nms"),
        ("原 band 融合 + fit（现主方法）", E1 / "ds1/d1_s224_abs_fitbox"),
        ("band 配 Non-local", E9 / "ds1/d1_s224_bias_band"),
        ("band 配 Non-local + fit", E9 / "ds1/d1_s224_bias_band_fitbox")],
     [(0, 2), (1, 2), (0, 3), (0, 4), (2, 4)]),
    ("数据集 1，旧标注（全部 pipe）", "ds1", "ds1old_f{f}_s100_hbatbox", None, [
        ("无 attention", E11 / "d1old_none"),
        ("box-mask 融合 + fit", E11 / "d1old_boxmask_fitbox"),
        ("原 band 融合 + fit（现主方法）", E11 / "d1old_band_fitbox"),
        ("band 配 Non-local", E11 / "d1old_bias_band"),
        ("band 配 Non-local + fit", E11 / "d1old_bias_band_fitbox")],
     [(0, 2), (1, 2), (0, 3), (0, 4), (2, 4)]),
]


def main():
    L = ["# 划分泄露的影响：去掉与训练集有内容重叠的测试图（2026-11-30）", "",
         "不重训；阈值仍在完整的合并验证集上选；10 seeds，按 seed 配对。重叠图的确认见 data/splits/overlap_audit.md。", ""]
    for title, ds, data, cat, rows, pairs in SETS:
        drop, n_pairs = affected(ds)
        R = {k: {m: [metrics(root, data, s, d, cat) for s in range(10)] for m, d in (("full", {}), ("clean", drop))}
             for k, (_, root) in enumerate(rows)}
        n_full, n_clean = R[0]["full"][0]["n"], R[0]["clean"][0]["n"]
        L += [f"## {title}", "", f"确认的重叠对 {n_pairs} 对；去掉的测试原图：" +
              "；".join(f"fold {f}：{', '.join(sorted(v))}" for f, v in drop.items() if v) + f"（测试目标 {n_full} → {n_clean}）", "",
              "| 方法 | F1 全部测试图 | F1 去掉重叠图 | 变化 | AP50 全部 | AP50 去掉 |", "|---|---|---|---|---|---|"]
        for k, (name, _) in enumerate(rows):
            a = np.mean([x["F1"] for x in R[k]["full"]]); b = np.mean([x["F1"] for x in R[k]["clean"]])
            L.append(f"| {name} | {a:.3f} | {b:.3f} | {b - a:+.3f} | {np.mean([x['AP50'] for x in R[k]['full']]):.3f} | "
                     f"{np.mean([x['AP50'] for x in R[k]['clean']]):.3f} |")
        L += ["", "| 配对（B − A） | ΔF1 全部测试图 | ΔF1 去掉重叠图 |", "|---|---|---|"]
        for i, j in pairs:
            cells = []
            for m in ("full", "clean"):
                p = paired([x["F1"] for x in R[i][m]], [x["F1"] for x in R[j][m]])
                cells.append(f"{p['delta_mean']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}]，{p['wins']}/{p['losses']}")
            L.append(f"| {rows[i][0]} → {rows[j][0]} | " + " | ".join(cells) + " |")
        L.append("")
    txt = "\n".join(L)
    (HERE / "leak_check.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
