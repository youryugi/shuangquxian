#!/usr/bin/env bash
# 第 4 轮（新 seed 20–29 复现）全流程，在 IWAC1 的工作副本里运行：
#   cd ~/split_v2_mirror/experiments/revision/exp18_band_pretrain && nohup setsid bash r4.sh update freeze > runs_aux/pipeline_r4.log 2>&1 &
# 参数 = 要跑的 BatchNorm 处理方式（第一个是第 3 轮按验证集选中的，其余是次要比较）。
# 定框参数固定用各变体在 seed 0–9 上选出的那组（eval_aux.py build --fixed）。
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
{
  echo "c_off_none none none - update"
  echo "c_off_band band none - update"
  echo "c_off_boxmask boxmask none - update"
  for BN in "$@"; do
    case $BN in update) T="";; freeze) T="f";; joint) T="j";; *) echo "bad bn $BN" >&2; exit 1;; esac
    echo "c_aux${T}_both_band band both - $BN"
    echo "c_aux${T}_both_boxmask boxmask both - $BN"
    if [ "$BN" != freeze ]; then echo "c_aux${T}_both0_band band both 0 $BN"; fi
  done
} > arms_r4.txt
SEEDS="20 21 22 23 24 25 26 27 28 29"
bash run_round.sh arms_r4.txt "20 21 22 23 24" "25 26 27 28 29"
python -X utf8 eval_aux.py build --fixed --seeds $SEEDS \
    --sources $(awk '$2 != "none" {print $1}' arms_r4.txt | tr '\n' ' ') > runs_aux/build_r4.log 2>&1
grep -q "build done" runs_aux/build_r4.log
python -X utf8 eval_aux.py table --seeds $SEEDS --out aux_seed20_29.md > /dev/null
echo "PIPELINE_DONE $(date +%T)"
