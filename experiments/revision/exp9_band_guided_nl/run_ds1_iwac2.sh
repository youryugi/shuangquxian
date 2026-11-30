#!/usr/bin/env bash
# 在 IWAC2 的镜像里跑数据集 1 的 seed 5–9；结果由 IWAC1 的 run_ds1.sh 拉回。
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p runs
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
cd ../exp1_basic
python run_seeds.py --exps d1_s224_nl_none d1_s224_nl_band d1_s224_bias_band d1_s224_bias_boxmask --seeds 5 6 7 8 9 \
    --runs ../exp9_band_guided_nl/runs --jobs 10 --workers 1 > ../exp9_band_guided_nl/runs/queue_ds1.log 2>&1 \
    || echo QUEUE_FAILED >> ../exp9_band_guided_nl/runs/queue_ds1.log
