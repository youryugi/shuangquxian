"""诊断：注意力头在训练图上和测试图上的预测质量差多少（旁路版 band，seed 10 / 0，5 折）。
python diag_trainmap.py  （在 exp15_band_attention 目录下运行）"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "exp15_band_attention"))
import train_ba as T
tb, nl = T.tb, T.nl
import importlib
M = importlib.import_module("methods.ctxbh")
REV = Path(__file__).resolve().parent.parent
for ds, pre, seed in (("ds2", "c_", 10), ("ds1old", "d1old_", 10), ("ds1", "d1_s224_", 0)):
    res = {}
    for f in range(5):
        data_dir = REV / "shared" / "datasets" / f"{ds}_f{f}_s100_hbatbox"
        manifest = json.load(open(data_dir / "manifest.json", encoding="utf-8"))
        if ds != "ds2":
            sets = {p: tb.PreparedDataset(data_dir, p, "masks_band") for p in ("train", "val", "test")}
        else:
            ann = json.load(open(manifest["hbat_json"], encoding="utf-8"))
            sets = {p: nl.AffDataset(data_dir, p, "center", ann, "masks_band") for p in ("train", "val", "test")}
        model = M.build("band", seed).to(tb.device)
        model.load_state_dict(torch.load(REV / "exp16_version_a" / "runs" / ds / f"{pre}ba_ctxbh_band" / f"f{f}_seed{seed}" / "final.pth", map_location=tb.device))
        model.eval(); model.attn_override = None
        for p, d in sets.items():
            I = U = 0; rec = []
            with torch.no_grad():
                for i in range(len(d)):
                    img, *_, band, meta = d[i]
                    a = torch.sigmoid(model(img.unsqueeze(0).to(tb.device))[3][0, 0]).float().cpu().numpy() > 0.5
                    b = band[0].numpy() > 0.5
                    I += (a & b).sum(); U += (a | b).sum()
                    if b.sum(): rec.append((a & b).sum() / b.sum())
            res.setdefault(p, []).append((I / max(U, 1), float(np.mean(rec))))
    print(ds, {p: "IoU %.3f  band 像素召回 %.3f" % tuple(np.mean(v, axis=0)) for p, v in res.items()})
