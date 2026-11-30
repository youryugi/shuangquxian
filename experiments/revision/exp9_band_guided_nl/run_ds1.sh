#!/usr/bin/env bash
# 实验 9 在数据集 1 上的复现（IWAC1）：seed 0–4 在本机，seed 5–9 在 IWAC2 的镜像（run_ds1_iwac2.sh），拉回后汇总 + 拟合定框。
#   nohup setsid bash run_ds1.sh > runs/ds1_pipeline.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/ds1_pipeline.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
EXPS="d1_s224_nl_none d1_s224_nl_band d1_s224_bias_band d1_s224_bias_boxmask"
cd ../exp1_basic
python run_seeds.py --exps $EXPS --seeds 0 1 2 3 4 --runs ../exp9_band_guided_nl/runs --jobs 10 --workers 1
echo "LOCAL_DONE $(date +%T)"
REMOTE=exp9_mirror/experiments/revision/exp9_band_guided_nl/runs
until ssh -o BatchMode=yes iwac2 "grep -qE 'ALL_DONE|QUEUE_FAILED' ~/$REMOTE/queue_ds1.log"; do sleep 30; done
rsync -a "iwac2:$REMOTE/ds1/" ../exp9_band_guided_nl/runs/ds1/
rsync -a --include 'd1_*/***' --exclude '*' "iwac2:$REMOTE/cache/" ../exp9_band_guided_nl/runs/cache/
mkdir -p ../exp9_band_guided_nl/runs/iwac2_logs
rsync -a --include 'log_d1_*.txt' --include 'queue_ds1.log' --exclude '*' "iwac2:$REMOTE/" ../exp9_band_guided_nl/runs/iwac2_logs/
for e in $EXPS; do for f in 0 1 2 3 4; do for s in 0 1 2 3 4 5 6 7 8 9; do
    test -f "../exp9_band_guided_nl/runs/ds1/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
done; done; done
cd ../exp9_band_guided_nl
echo "TRAIN_DONE $(date +%T)"
python eval_d1.py post > runs/post_ds1.log 2>&1
python eval_d1.py table > /dev/null
echo "PIPELINE_DONE $(date +%T)"
