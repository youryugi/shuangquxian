#!/usr/bin/env bash
# 第 3 轮全流程（IWAC1 的工作副本里）：
#   cd ~/split_v2_mirror/experiments/revision/exp18_band_pretrain && nohup setsid bash r3.sh > runs_aux/pipeline_r3.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
bash run_round.sh arms_r3.txt "0 1 2 3 4" "5 6 7 8 9"
python -X utf8 eval_aux.py build --sources $(awk '{print $1}' arms_r3.txt | tr '\n' ' ') > runs_aux/build_r3.log 2>&1
grep -q "build done" runs_aux/build_r3.log
python -X utf8 eval_aux.py table --out aux.md > /dev/null
echo "PIPELINE_DONE $(date +%T)"
