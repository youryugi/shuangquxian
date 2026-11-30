#!/usr/bin/env bash
# 实验 11 全流程：IWAC1 seed 0–4，IWAC2 镜像 seed 5–9（由本脚本经 ssh 启动）→ 拉回 → 定框 → 汇总。
#   mkdir -p runs && nohup setsid bash run_old.sh > runs/pipeline.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/pipeline.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
EXPS="d1old_none d1old_band d1old_boxmask d1old_nl_none d1old_nl_band d1old_bias_band d1old_bias_boxmask"
MINE=../exp11_ds1_old_annotation/runs
REMOTE=exp9_mirror/experiments/revision/exp11_ds1_old_annotation/runs
ssh -o BatchMode=yes iwac2 "mkdir -p ~/$REMOTE && cd ~/exp9_mirror/experiments/revision/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate gpr && (python run_seeds.py --exps $EXPS --seeds 5 6 7 8 9 --runs $MINE --jobs 10 --workers 1 > $MINE/queue.log 2>&1 || echo QUEUE_FAILED >> $MINE/queue.log)' > /dev/null 2>&1 < /dev/null &)"
cd ../exp1_basic
python run_seeds.py --exps $EXPS --seeds 0 1 2 3 4 --runs $MINE --jobs 10 --workers 1
echo "LOCAL_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'ALL_DONE|QUEUE_FAILED' ~/$REMOTE/queue.log"; do sleep 20; done
rsync -a "iwac2:$REMOTE/ds1old/" $MINE/ds1old/
rsync -a "iwac2:$REMOTE/cache/" $MINE/cache/
for e in $EXPS; do for f in 0 1 2 3 4; do for s in 0 1 2 3 4 5 6 7 8 9; do
    test -f "$MINE/ds1old/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
done; done; done
cd ../exp11_ds1_old_annotation
echo "TRAIN_DONE $(date +%T)"
python eval_old.py table > /dev/null
echo "TABLE_DONE $(date +%T)"
python eval_old.py post > runs/post.log 2>&1
python eval_old.py table > /dev/null
echo "PIPELINE_DONE $(date +%T)"
