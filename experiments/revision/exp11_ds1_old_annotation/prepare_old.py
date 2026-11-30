"""实验 11：用旧标注（data/primary_roboflow/selected_318_hbat，原论文时期的 HBAT 格式自标注）导出数据集 1。

    python prepare_old.py        # → ../shared/datasets/ds1old_f{0..4}_s100_hbatbox/

- 划分用现在数据集 1 的同一份（data/splits/dataset1_roboflow.json），只保留有旧标注的 106 个原图（全部是 pipe）；
  旧标注通过划分文件里的 legacy_hbat_files 对应到官方导出包的图（三份副本几何相同）。
- 旧标注在原图坐标系里，所以不做现在的绘图区裁剪（crop.json 只对应新标注）。
- 检测框 = 旧 band 标注推出的框（一条双曲线一个），与现在的协议相同。
- 没有旧标注的原图：训练集跳过（--missing-mask skip），验证 / 测试集里删掉（否则它们会变成"没有目标的图"）。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared"
sys.path.insert(0, str(SHARED))
import common  # noqa: E402
import prepare_data  # noqa: E402

OLD = common.REPO / "data/primary_roboflow/selected_318_hbat/annotations.json"
common.DATASETS["ds1"]["crop_json"] = None

for fold in range(5):
    out = SHARED / "datasets" / f"ds1old_f{fold}_s100_hbatbox"
    sys.argv = ["prepare_data.py", "--dataset", "ds1", "--fold", str(fold), "--subset", "100", "--box-source", "hbat",
                "--hbat-json", str(OLD), "--missing-mask", "skip", "--out", str(out)]
    prepare_data.main()
    gt = json.load(open(out / "gt_boxes.json", encoding="utf-8"))
    drop = {ph: [s for s, r in gt[ph].items() if not r["band_key"]] for ph in ("val", "test")}
    for name in ("gt_boxes.json", "gt_boxes_official.json", "gt_boxes_hbat.json"):
        g = json.load(open(out / name, encoding="utf-8"))
        for ph, stems in drop.items():
            for s in stems:
                g[ph].pop(s)
        json.dump(g, open(out / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for ph, stems in drop.items():
        for s in stems:
            for sub in ("images", "labels", "masks_band", "masks_box"):
                for p in (out / sub / ph).glob(s + ".*"):
                    p.unlink()
    g = json.load(open(out / "gt_boxes.json", encoding="utf-8"))
    man = json.load(open(out / "manifest.json", encoding="utf-8"))
    man.update(dataset="ds1old", annotation="legacy selected_318_hbat (no crop)", dropped_val_test={k: len(v) for k, v in drop.items()},
               n_images={ph: len(g[ph]) for ph in g}, n_boxes={ph: sum(len(r["boxes"]) for r in g[ph].values()) for ph in g},
               n_items={ph: len({r["item"] for r in g[ph].values()}) for ph in g})
    json.dump(man, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"fold {fold}: images {man['n_images']} boxes {man['n_boxes']} items {man['n_items']} | dropped {man['dropped_val_test']}")
