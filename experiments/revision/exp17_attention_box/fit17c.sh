#!/usr/bin/env bash
# 实验 17 第 8 轮筛选的 fit 阶段（GPU 版 prefit：FIT_DEVICE=cuda；build 只读缓存、不设 FIT_DEVICE）。
# cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash fit17c.sh > fit17c.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
M="${M:-cld stp stc}"; ARM="${ARM:-band}"; RS=runs_screen17
SRC="ba_ctxbh_$ARM"; for m in $M; do SRC="$SRC ba_${m}_$ARM"; done
TAG=$(echo $M | tr ' ' '_')
FIT=../exp15_band_attention/fit15.py
echo "START $(date +%T)"
FIT_DEVICE=cuda python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds2.log 2>&1 || echo "PREFIT_FAILED ds2"
FIT_DEVICE=cuda python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds1old.log 2>&1 || echo "PREFIT_FAILED ds1old"
FIT_DEVICE=cuda python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds1.log 2>&1 || echo "PREFIT_FAILED ds1"
echo "PREFIT_DONE $(date +%T)"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs $RS > $RS/build_${TAG}_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs $RS > $RS/build_${TAG}_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs $RS > $RS/build_${TAG}_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' $RS/build_${TAG}_*.log | wc -l)/3"
echo "ALLFIT_DONE $(date +%T)"
