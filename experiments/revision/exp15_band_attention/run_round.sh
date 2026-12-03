#!/usr/bin/env bash
# 一轮实验：两台机器同时跑（IWAC1 seed 0–4，IWAC2 seed 5–9），跑完拉回 IWAC2 的结果、汇总。
#   在 IWAC1 的工作副本里：cd ~/split_v2_mirror/experiments/revision/exp15_band_attention
#   nohup setsid bash run_round.sh <轮名> "<方法...>" "<run 名...>" > runs/<轮名>.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
ROUND=$1; METHODS=$2; EXPS=$3; JOBS=${JOBS:-12}
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
mkdir -p runs results
echo "ROUND $ROUND START $(date +%T)  methods: $METHODS"
R=split_v2_mirror/experiments/revision/exp15_band_attention
ssh -o BatchMode=yes iwac2 "cd ~/$R && mkdir -p runs && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 5 6 7 8 9 --runs ../exp15_band_attention/runs --jobs $JOBS --workers 1 && echo IWAC2_DONE_$ROUND || echo IWAC2_FAILED_$ROUND' > runs/iwac2_$ROUND.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 0 1 2 3 4 --runs ../exp15_band_attention/runs --jobs $JOBS --workers 1)
echo "LOCAL_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_(DONE|FAILED)_$ROUND' ~/$R/runs/iwac2_$ROUND.log"; do sleep 20; done
ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE_$ROUND ~/$R/runs/iwac2_$ROUND.log" || echo "IWAC2 FAILED (see runs/iwac2_$ROUND.log there)"
for d in ds2 ds1old; do rsync -a --exclude '*.pth' "iwac2:$R/runs/$d/" runs/$d/ 2>/dev/null || true; done
rsync -a "iwac2:$R/runs/iwac2_$ROUND.log" runs/ || true
echo "PULLED $(date +%T)"
echo "failed runs: $(grep -cE 'rc=[1-9]' runs/run_seeds.log) local, $(ssh iwac2 "grep -cE 'rc=[1-9]' ~/$R/runs/run_seeds.log")  iwac2"
python eval_ba.py --methods $METHODS --out results/$ROUND.md > /dev/null && echo "TABLE results/$ROUND.md"
echo "ROUND_DONE $ROUND $(date +%T)"
