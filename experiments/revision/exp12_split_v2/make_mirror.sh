#!/usr/bin/env bash
# 建 v2 工作副本（IWAC1）：代码从本仓库复制，data/ 下除 splits 外都链接到本仓库，data/splits 用 v2 划分（改成 v1 的文件名），
# 再按原来的参数导出数据。用法：bash make_mirror.sh   （约 5 分钟）
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
M=$HOME/split_v2_mirror
mkdir -p $M/experiments/revision $M/tools $M/data/splits
for d in exp1_basic exp6_band_read exp7_band_positive exp8_fusion_path exp9_band_guided_nl exp11_ds1_old_annotation exp12_split_v2; do
    rsync -a --exclude 'runs*' --exclude 'results' --exclude '__pycache__' --exclude 'edited' --exclude 'models' "$REPO/experiments/revision/$d" $M/experiments/revision/
done
rsync -a --exclude 'datasets' --exclude '__pycache__' "$REPO/experiments/revision/shared" $M/experiments/revision/
rsync -a --exclude '__pycache__' "$REPO/tools/annotation" "$REPO/tools/splits" $M/tools/
for d in "$REPO"/data/*; do
    n=$(basename "$d")
    [ "$n" = splits ] || ln -sfn "$d" "$M/data/$n"
done
cp "$REPO/data/splits/dataset1_roboflow_v2.json" $M/data/splits/dataset1_roboflow.json
cp "$REPO/data/splits/dataset2_mendeley_v2.json" $M/data/splits/dataset2_mendeley.json
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
cd $M/experiments/revision/shared
for f in 0 1 2 3 4; do
    python prepare_data.py --dataset ds2 --fold $f --subset 100 --box-source hbat > /dev/null &
    python prepare_data.py --dataset ds1 --fold $f --subset 100 --box-source hbat > /dev/null &
done
wait
python ../exp11_ds1_old_annotation/prepare_old.py | grep '^fold'
python - <<'PY'
import json
for ds in ("ds2", "ds1", "ds1old"):
    for f in range(5):
        m = json.load(open(f"datasets/{ds}_f{f}_s100_hbatbox/manifest.json"))
        print(ds, f, m["split_file"] if "split_file" in m else "", m["n_images"], m.get("n_boxes"))
PY
