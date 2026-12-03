"""实验 17 试跑的比较：只看验证集 F1（合并给定折，验证集上取最优阈值）。python pilot17.py <ds> <prefix> <seed> <folds,> <exp[@runs目录]> ..."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a
ds, pre, seed, folds = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")]
for spec in sys.argv[5:]:
    exp, _, rd = spec.partition("@")
    base = (HERE.parent / "exp16_version_a" / rd) if rd else (a.R12 if exp.startswith("off_") and ds == "ds1" else a.R16)
    sv, tv, nv = [], [], 0
    try:
        for f in folds:
            g = a.v2.gt(ds, f)
            x, y, n = a.ev.collect(json.load(open(base / ds / (pre + exp) / f"f{f}_seed{seed}" / "preds_val.json")), g["val"])
            sv.append(x); tv.append(y); nv += n
    except FileNotFoundError:
        print(f"{spec:40s} （缺）"); continue
    sv, tv = np.concatenate(sv), np.concatenate(tv)
    conf, f1 = a.ev.select_conf(sv, tv, nv)
    print(f"{spec:40s} val F1 {f1:.3f}  AP50 {float(a.ev.ap50(sv, tv, nv)):.3f}  (n={nv})")
