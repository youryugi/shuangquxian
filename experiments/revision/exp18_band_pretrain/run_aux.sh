#!/usr/bin/env bash
# 实验 18 第 2 轮全流程，在 IWAC1 的工作副本里运行：
#   cd ~/split_v2_mirror/experiments/revision/exp18_band_pretrain && mkdir -p runs_aux && nohup setsid bash run_aux.sh > runs_aux/pipeline.log 2>&1 &
# IWAC1 训练 seed 0–4，IWAC2（同路径的副本）训练 seed 5–9；各自算自己那几个 seed 的拟合缓存，
# IWAC2 做完后拉回来，在 IWAC1 选参、汇总。
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
E=split_v2_mirror/experiments/revision/exp18_band_pretrain
rsync -a --exclude 'runs*' --exclude logs --exclude results --exclude __pycache__ ./ "iwac2:$E/"
ssh -o BatchMode=yes iwac2 "cd ~/$E && mkdir -p runs_aux && (nohup setsid bash train_queue.sh 5 6 7 8 9 > runs_aux/queue.log 2>&1 < /dev/null &)"
echo "IWAC2_STARTED $(date +%T)"
bash train_queue.sh 0 1 2 3 4 > runs_aux/queue.log 2>&1
grep -q QUEUE_DONE runs_aux/queue.log
echo "LOCAL_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'QUEUE_DONE|QUEUE_FAILED' ~/$E/runs_aux/queue.log"; do sleep 20; done
ssh -o BatchMode=yes iwac2 "grep -q QUEUE_DONE ~/$E/runs_aux/queue.log" || { echo "IWAC2 failed"; echo PIPELINE_FAILED; exit 1; }
for d in ds2 cache; do rsync -a --exclude '*.pth' "iwac2:$E/runs_aux/$d/" runs_aux/$d/; done
mkdir -p runs_aux/iwac2_logs && rsync -a "iwac2:$E/runs_aux/logs/" runs_aux/iwac2_logs/
echo "PULLED $(date +%T)"
for e in c_aux_ds1_band c_aux_aug_band c_aux_both_band c_aux_both0_band c_aux_both_boxmask; do
  for f in 0 1 2 3 4; do for s in 0 1 2 3 4 5 6 7 8 9; do
    test -f "runs_aux/ds2/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
  done; done
done
python -X utf8 eval_aux.py build > runs_aux/build.log 2>&1
grep -q "build done" runs_aux/build.log
python -X utf8 eval_aux.py table > /dev/null
echo "PIPELINE_DONE $(date +%T)"
