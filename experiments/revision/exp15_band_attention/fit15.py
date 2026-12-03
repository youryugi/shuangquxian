"""实验 15 / 16 的拟合定框（后处理）：用 eval_v2.py 的 prefit / build（同一网格、合并验证集选参），只把 runs 目录、来源、seed 换掉。

    python fit15.py prefit --ds ds2 --seeds 0 1 2 3 4 --sources ba_pbt_band ba_pbt_boxmask [--jobs 8] [--runs <runs 目录>]
    python fit15.py build  --ds ds2 --sources ... [--seeds 0 ... 9] [--runs ...]
ds ∈ ds2（前缀 c_）/ ds1old（d1old_）/ ds1（d1_s224_，数据集 1 新标注）。build 只用 --seeds 给的 seed 选参（默认 0–9）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp12_split_v2"))
import eval_v2 as v2  # noqa: E402
import infer_bandbox as ib  # noqa: E402

v2.PREFIXES = {"ds2": ("c_",), "ds1old": ("d1old_",), "ds1": ("d1_s224_",)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prefit", "build"])
    ap.add_argument("--ds", required=True, choices=["ds2", "ds1old", "ds1"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--runs", default=str(HERE / "runs"))
    a = ap.parse_args()
    v2.RUNS = Path(a.runs).resolve()
    v2.CACHE = v2.RUNS / "cache"
    v2.SOURCES = tuple(a.sources)
    variants = v2.patch(a.ds)
    ib.SEEDS = list(a.seeds)
    if a.stage == "prefit":
        ib.prefit(variants, jobs=a.jobs)
    else:
        v2.build(a.ds)          # 每个变体一个进程（fork 继承上面设好的 ib.SEEDS）
