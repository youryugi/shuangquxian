#!/usr/bin/env bash
# 实验 17 另报：abx 各 arm + 拟合定框（后处理）。cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash fit17.sh > fit17.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
M="${M:-abx}"; ARMS="${ARMS:-band boxmask unsup}"
SRC=""; for a in $ARMS; do SRC="$SRC ba_${M}_$a"; done
FIT=../exp15_band_attention/fit15.py
echo "START $(date +%T)"
python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs --jobs 28 > runs/prefit_17_${M}_ds2.log 2>&1
python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs --jobs 28 > runs/prefit_17_${M}_ds1old.log 2>&1
python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs --jobs 28 > runs/prefit_17_${M}_ds1.log 2>&1
echo "PREFIT_DONE $(date +%T)"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs > runs/build_17_${M}_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_17_${M}_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_17_${M}_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' runs/build_17_${M}_*.log | wc -l)/3"
echo "FIT_DONE $(date +%T)"
