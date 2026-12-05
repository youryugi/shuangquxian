#!/usr/bin/env bash
# 实验 19 第 1 轮后半：等 run19.sh 结束（ALL_DONE），再做几何导出 → 几何质量 → 投票解码 → 汇总。
# cd ~/split_v2_mirror/experiments/revision/exp19_fpn_geometry && nohup setsid bash run19b.sh > run19b.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
until grep -q ALL_DONE run19.log; do sleep 60; done
grep -E "FAILED|builds done" run19.log
echo "EXPORT $(date +%T)"; python geo19.py export --jobs 6 || echo EXPORT_FAILED
echo "QUALITY $(date +%T)"; python geo19.py quality --jobs 24 > /dev/null || echo QUALITY_FAILED
echo "DECODE $(date +%T)"; python geo19.py decode --jobs 30 || echo DECODE_FAILED
echo "REPORT $(date +%T)"; python report19.py > /dev/null || echo REPORT_FAILED
echo "R1_DONE $(date +%T)"
