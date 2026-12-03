#!/usr/bin/env bash
# 一轮的训练 + 拟合缓存，在 IWAC1 的工作副本里运行（第 3、4 轮用；第 2 轮用的是 run_aux.sh）：
#   bash run_round.sh arms_r3.txt "0 1 2 3 4" "5 6 7 8 9"
# IWAC1 训练第一组 seed，IWAC2（同路径的副本）训练第二组；各自算自己那几个 seed 的拟合缓存，IWAC2 做完后拉回来并检查齐全。
# 之后的选参、汇总由调用者做（eval_aux.py build / table）。
set -euo pipefail
trap 'echo ROUND_FAILED' ERR
cd "$(dirname "$0")"
ARMS=$1; S1=$2; S2=$3
TAG=$(basename "$ARMS" .txt)
E=split_v2_mirror/experiments/revision/exp18_band_pretrain
rsync -a --exclude 'runs*' --exclude logs --exclude results --exclude __pycache__ ./ "iwac2:$E/"
ssh -o BatchMode=yes iwac2 "cd ~/$E && mkdir -p runs_aux && (nohup setsid bash train_queue.sh $ARMS $S2 > runs_aux/queue_$TAG.log 2>&1 < /dev/null &)"
echo "IWAC2_STARTED $(date +%T)"
bash train_queue.sh "$ARMS" $S1 > "runs_aux/queue_$TAG.log" 2>&1
grep -q QUEUE_DONE "runs_aux/queue_$TAG.log"
echo "LOCAL_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'QUEUE_DONE|QUEUE_FAILED' ~/$E/runs_aux/queue_$TAG.log"; do sleep 20; done
ssh -o BatchMode=yes iwac2 "grep -q QUEUE_DONE ~/$E/runs_aux/queue_$TAG.log" || { echo "IWAC2 failed"; echo ROUND_FAILED; exit 1; }
for d in ds2 cache; do rsync -a --exclude '*.pth' "iwac2:$E/runs_aux/$d/" runs_aux/$d/; done
mkdir -p runs_aux/iwac2_logs && rsync -a "iwac2:$E/runs_aux/logs/" runs_aux/iwac2_logs/
echo "PULLED $(date +%T)"
while read -r exp rest; do
  [ -z "$exp" ] && continue
  for f in 0 1 2 3 4; do for s in $S1 $S2; do
    test -f "runs_aux/ds2/$exp/f${f}_seed$s/metrics.json" || { echo "missing run: $exp f$f seed$s"; echo ROUND_FAILED; exit 1; }
  done; done
done < "$ARMS"
echo "ROUND_DONE $(date +%T)"
