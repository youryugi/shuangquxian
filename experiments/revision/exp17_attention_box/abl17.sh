#!/usr/bin/env bash
# 实验 17 第 6 轮消融（第 9 轮复现跑完后接着跑）：补 pbt（R + T）和 pbsr（R + S），band / box-mask 两个 arm，seed 与实验 16 相同；只看网络输出，不做 fit。
# cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash abl17.sh > abl17.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
until grep -q "^ALL_DONE" rep17.log || ! pgrep -f "[r]ep17.sh" > /dev/null; do sleep 30; done
echo "REP_FINISHED $(date +%T) $(tail -1 rep17.log)"
export ARMS="band boxmask" JOBS=${JOBS:-14}
for m in pbt pbsr; do M=$m bash run17.sh > pipeline_$m.log 2>&1; echo "TRAIN $m $(date +%T) $(tail -1 pipeline_$m.log)"; done
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
python abl17.py > /dev/null && echo "ABL_DONE $(date +%T)"
