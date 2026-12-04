#!/usr/bin/env bash
# 实验 19 第 3 轮后半：等第 2 轮汇总完（R2_DONE）和第 3 轮训练完（R3_TRAIN_DONE），再 fit（fpi224）→ 实例导出 → 实例图定框 → 汇总。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
until grep -q "^R2_DONE" run19r2.log && grep -q "^R3_TRAIN_DONE" run19r3.log; do sleep 30; done
tail -1 run19r3.log
SRC="ba_fpi224_band ba_fpi224_boxmask"
FIT_DEVICE=cuda python ../exp15_band_attention/fit15.py prefit --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 --jobs 4 > runs_r2/prefit_r3.log 2>&1 || echo PREFIT_FAILED
python ../exp15_band_attention/fit15.py build --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 > runs_r2/build_r3.log 2>&1 || echo BUILD_FAILED
python inst19.py export --jobs 4 || echo EXPORT_FAILED
python inst19.py decode --jobs 16 || echo DECODE_FAILED
python inst19.py report > /dev/null || echo REPORT_FAILED
echo "R3_DONE $(date +%T)"
