"""实验 17 筛选：只看验证集。每个 seed 合并 5 折验证集、取最优阈值的 F1，再对 seed 平均（seed 的前一半）。
python screen17.py <exp[@runs目录]> ...   （不带 @ 的从实验 16 的 runs 读；exp 不带数据集前缀）"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "exp16_version_a"))
import abl16 as a
SET = [("ds1", "d1_s224_", [0, 1, 2, 3, 4]), ("ds1:pipe", "d1_s224_", [0, 1, 2, 3, 4]), ("ds2", "c_", [10, 11, 12, 13, 14]), ("ds1old", "d1old_", [10, 11, 12, 13, 14])]
print(f"{'':44s}" + "".join(f"{d:>16s}" for d, _, _ in SET) + "   （验证集 F1 / AP50）")
for spec in sys.argv[1:]:
    exp, _, rd = spec.partition("@")
    row = []
    for ds, pre, seeds in SET:
        ds, _, cat = ds.partition(":")
        base = (HERE.parent / "exp16_version_a" / rd) if rd else (a.R12 if exp.startswith("off_") and ds == "ds1" else a.R16)
        f1, ap = [], []
        try:
            for s in seeds:
                sv, tv, nv = [], [], 0
                for f in range(5):
                    x, y, n = a.ev.collect(json.load(open(base / ds / (pre + exp) / f"f{f}_seed{s}" / "preds_val.json")), {k: r for k, r in a.v2.gt(ds, f)["val"].items() if not cat or r.get("category") == cat})
                    sv.append(x); tv.append(y); nv += n
                sv, tv = np.concatenate(sv), np.concatenate(tv)
                f1.append(a.ev.select_conf(sv, tv, nv)[1]); ap.append(float(a.ev.ap50(sv, tv, nv)))
            row.append(f"{np.mean(f1):.3f} / {np.mean(ap):.3f}")
        except FileNotFoundError:
            row.append("（缺）")
    print(f"{spec:44s}" + "".join(f"{r:>16s}" for r in row))
