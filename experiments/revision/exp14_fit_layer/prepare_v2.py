"""在本机导出 v2 划分（不泄露）的数据，供实验 14 用。

实验 12 / 13 是在旧主机的工作副本 ~/split_v2_mirror 里跑的（make_mirror.sh：把 data/splits/*_v2.json 改成 v1 的文件名再导出）。
本机不建工作副本：把 shared/common.py 里的划分文件指到 *_v2.json，用同一个 prepare_data.py、同样的参数，
导出到 shared/datasets_v2/（v1 的 shared/datasets/ 不动）。

    python prepare_v2.py --dataset ds2
    python prepare_v2.py --dataset ds1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
sys.path.insert(0, str(REV / "shared"))
import common  # noqa: E402
import prepare_data  # noqa: E402

OUT = REV / "shared" / "datasets_v2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ds1", "ds2"])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    cfg = common.DATASETS[a.dataset]
    cfg["split"] = cfg["split"].with_name(cfg["split"].stem + "_v2.json")
    assert cfg["split"].exists(), cfg["split"]
    for f in a.folds:
        out = OUT / f"{a.dataset}_f{f}_s100_hbatbox"
        sys.argv = ["prepare_data.py", "--dataset", a.dataset, "--fold", str(f), "--subset", "100", "--box-source", "hbat", "--out", str(out)]
        prepare_data.main()
        m = json.load(open(out / "manifest.json", encoding="utf-8"))
        assert m["split_file"].endswith("_v2.json"), m["split_file"]
        print(f"fold {f}: {m['split_file']}  images {m['n_images']}  boxes {m['n_boxes']}", flush=True)


if __name__ == "__main__":
    main()
