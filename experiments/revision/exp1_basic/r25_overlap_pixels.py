"""第 25 轮诊断：真值带掩码里，多条带重叠的像素有多少？union（np.maximum）丢掉了多少信息。只读标注，不训练。"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "tools" / "annotation"))
import hbat
ann = json.load(open(REPO / "data/additional_utilities/hbat/annotations.json", encoding="utf-8"))
U = O = 0; imgs = img_ov = 0; objs = obj_ov = 0; fr = []
for k, lst in ann.items():
    size = (224, 224)
    ms = []
    for o in lst:
        try: m = np.array(hbat.band_mask(o, size), dtype=np.uint8) > 0
        except Exception: continue
        if m.any(): ms.append(m)
    if not ms: continue
    s = np.sum(ms, 0); u = (s >= 1).sum(); ov = (s >= 2).sum()
    U += u; O += ov; imgs += 1; objs += len(ms)
    if ov: img_ov += 1
    for i, m in enumerate(ms):
        f = (m & (np.sum([x for j, x in enumerate(ms) if j != i], 0) >= 1)).sum() / m.sum() if len(ms) > 1 else 0
        fr.append(f)
fr = np.array(fr)
print(f"images {imgs}, bands {objs}; images with any band overlap: {img_ov}")
print(f"union pixels {U}, pixels covered by >=2 bands {O} ({O/U:.1%})")
print(f"per band: fraction of its pixels shared with another band: mean {fr.mean():.1%}, median {np.median(fr):.1%}; bands with >20% shared: {(fr>0.2).mean():.1%}; >50%: {(fr>0.5).mean():.1%}")
