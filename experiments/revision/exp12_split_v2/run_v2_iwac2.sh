#!/usr/bin/env bash
# IWAC2 部分（由 run_v2.sh 经 ssh 启动）：训练 seed 5–9 → 算这些 seed 的拟合缓存。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
source ./arms.sh
ok=1
(cd ../exp1_basic && python run_seeds.py --exps $DS2 --seeds 5 6 7 8 9 --runs ../exp12_split_v2/runs --jobs 10 --workers 1) || ok=0
(cd ../exp12_split_v2 && python eval_v2.py prefit --ds ds2 --seeds 5 6 7 8 9 > runs/prefit_ds2.log 2>&1) &
(cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 5 6 7 8 9 --runs ../exp12_split_v2/runs --jobs 10 --workers 1) || ok=0
wait
python eval_v2.py prefit --ds ds1 --seeds 5 6 7 8 9 > runs/prefit_ds1.log 2>&1 || ok=0
python eval_v2.py prefit --ds ds1old --seeds 5 6 7 8 9 > runs/prefit_ds1old.log 2>&1 || ok=0
grep -q "prefit done" runs/prefit_ds2.log || ok=0
[ $ok = 1 ] && echo "IWAC2_DONE $(date +%T)" || echo "IWAC2_FAILED $(date +%T)"
