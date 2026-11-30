#!/usr/bin/env bash
# 实验 12 全流程，在 IWAC1 的工作副本 ~/split_v2_mirror 里运行：
#   cd ~/split_v2_mirror/experiments/revision/exp12_split_v2 && mkdir -p runs && nohup setsid bash run_v2.sh > runs/pipeline.log 2>&1 &
# IWAC1 训练 seed 0–4，IWAC2（同路径的副本，由本脚本经 ssh 启动 run_v2_iwac2.sh）训练 seed 5–9；
# 两边各自算自己那几个 seed 的拟合缓存，IWAC2 做完后拉回来，在 IWAC1 选参、汇总。
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/pipeline.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
source ./arms.sh
ssh -o BatchMode=yes iwac2 "cd ~/split_v2_mirror/experiments/revision/exp12_split_v2 && mkdir -p runs && (nohup setsid bash run_v2_iwac2.sh > runs/iwac2.log 2>&1 < /dev/null &)"
echo "IWAC2_STARTED $(date +%T)"
cd ../exp1_basic
python run_seeds.py --exps $DS2 --seeds 0 1 2 3 4 --runs ../exp12_split_v2/runs --jobs 10 --workers 1
echo "DS2_TRAIN_DONE $(date +%T)"
(cd ../exp12_split_v2 && python eval_v2.py prefit --ds ds2 --seeds 0 1 2 3 4 > runs/prefit_ds2.log 2>&1) &
python run_seeds.py --exps $DS1 --seeds 0 1 2 3 4 --runs ../exp12_split_v2/runs --jobs 10 --workers 1
wait
echo "LOCAL_TRAIN_DONE $(date +%T)"
cd ../exp12_split_v2
python eval_v2.py prefit --ds ds1 --seeds 0 1 2 3 4 > runs/prefit_ds1.log 2>&1
python eval_v2.py prefit --ds ds1old --seeds 0 1 2 3 4 > runs/prefit_ds1old.log 2>&1
echo "LOCAL_PREFIT_DONE $(date +%T)"
R=split_v2_mirror/experiments/revision/exp12_split_v2/runs
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/iwac2.log"; do sleep 20; done
ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE ~/$R/iwac2.log" || { echo "IWAC2 failed"; echo PIPELINE_FAILED; exit 1; }
for d in ds2 ds1 ds1old cache; do rsync -a --exclude '*.pth' "iwac2:$R/$d/" runs/$d/; done
mkdir -p runs/iwac2_logs && rsync -a --include '*.log' --include 'log_*.txt' --exclude '*' "iwac2:$R/" runs/iwac2_logs/
echo "PULLED $(date +%T)"
for e in $DS2 $DS1; do
    case $e in d1old_*) ds=ds1old;; d1_*) ds=ds1;; *) ds=ds2;; esac
    for f in 0 1 2 3 4; do for s in 0 1 2 3 4 5 6 7 8 9; do
        test -f "runs/$ds/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
    done; done
done
python eval_v2.py build --ds ds2 > runs/build_ds2.log 2>&1 &
python eval_v2.py build --ds ds1 > runs/build_ds1.log 2>&1 &
python eval_v2.py build --ds ds1old > runs/build_ds1old.log 2>&1 &
wait
grep -q "build done" runs/build_ds2.log && grep -q "build done" runs/build_ds1.log && grep -q "build done" runs/build_ds1old.log
python eval_v2.py table > /dev/null
echo "PIPELINE_DONE $(date +%T)"
