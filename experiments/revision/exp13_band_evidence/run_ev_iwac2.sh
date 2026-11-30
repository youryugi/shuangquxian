#!/usr/bin/env bash
# IWAC2 部分（由 run_ev.sh 经 ssh 启动）：训练 seed 5–9 → 判断依据（新组 + 实验 12 参照组）→ 拟合缓存。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
source ./arms.sh
ok=1
(cd ../exp1_basic && python run_seeds.py --exps $NEW_DS2 $NEW_DS1 --seeds 5 6 7 8 9 --runs ../exp13_band_evidence/runs --jobs 10 --workers 1) || ok=0
python evidence.py --runs runs --exps $NEW_DS2 $NEW_DS1 --seeds 5 6 7 8 9 > runs/evidence_new.log 2>&1 || ok=0
python evidence.py --runs ../exp12_split_v2/runs --exps $REF_EV --seeds 5 6 7 8 9 > runs/evidence_ref.log 2>&1 || ok=0
python eval_ev.py prefit --ds ds2 --seeds 5 6 7 8 9 > runs/prefit_ds2.log 2>&1 || ok=0
python eval_ev.py prefit --ds ds1 --seeds 5 6 7 8 9 > runs/prefit_ds1.log 2>&1 || ok=0
[ $ok = 1 ] && echo "IWAC2_DONE $(date +%T)" || echo "IWAC2_FAILED $(date +%T)"
