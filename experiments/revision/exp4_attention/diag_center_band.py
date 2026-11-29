# 检测头在框中心格能看到多少 GT band（28x28，3x3 卷积窗口）
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp5_signal_edit"))
import signal_edit as se

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - ix*iy
    return ix*iy/u if u > 0 else 0

at_c, frac, wmax = [], [], []
for f, stem, path, g in se.test_items():
    for o in se.band_objects(g):
        hb = se.hbat.hyperbola_to_bbox(o, (224, 224))
        if hb is None: continue
        h = [hb["x1"], hb["y1"], hb["x1"]+hb["width"], hb["y1"]+hb["height"]]
        b = max(g["boxes"], key=lambda b: iou(h, b))
        if iou(h, b) < 0.9: continue
        m = se.target_mask(o, 0.0, 1.0).reshape(28, 8, 28, 8).mean((1, 3))
        cx, cy = min(27, int((b[0]+b[2])/16)), min(27, int((b[1]+b[3])/16))
        win = m[max(0, cy-1):cy+2, max(0, cx-1):cx+2]
        at_c.append(m[cy, cx]); wmax.append(win.max()); frac.append(win.sum()/m.sum())
at_c, frac, wmax = map(np.array, (at_c, frac, wmax))
print("targets", len(at_c))
print("band value at center cell: mean %.3f | ==0: %.1f%% | <0.25: %.1f%%" % (at_c.mean(), 100*(at_c == 0).mean(), 100*(at_c < .25).mean()))
print("max band value in 3x3 window: mean %.3f | ==0: %.1f%%" % (wmax.mean(), 100*(wmax == 0).mean()))
print("share of the target's band inside the 3x3 window: median %.2f, quartiles %.2f / %.2f" % (np.median(frac), *np.percentile(frac, [25, 75])))
