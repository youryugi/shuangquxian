#!/usr/bin/env bash
# 实验 16 补充：只加上下文的对照 ctxf / ctxb（arm none），三个设置，seed 与主判断相同。只训练，不做 fit。
#   cd ~/split_v2_mirror/experiments/revision/exp16_version_a && nohup setsid bash run16d.sh > runs/pipeline_d.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
DS1="d1_s224_ba_ctxf_none d1_s224_ba_ctxb_none"
NEW="c_ba_ctxf_none c_ba_ctxb_none d1old_ba_ctxf_none d1old_ba_ctxb_none"
R=split_v2_mirror/experiments/revision/exp16_version_a
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 5 6 7 8 9 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && python run_seeds.py --exps $NEW --seeds 15 16 17 18 19 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > runs/iwac2_d.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
(cd ../exp1_basic && python run_seeds.py --exps $NEW --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
echo "LOCAL_TRAIN_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/runs/iwac2_d.log"; do sleep 30; done
ssh iwac2 "grep -q IWAC2_DONE ~/$R/runs/iwac2_d.log" || echo "IWAC2 FAILED"
for pair in ds1:d1_s224_ba_ctxf_none ds1:d1_s224_ba_ctxb_none ds2:c_ba_ctxf_none ds2:c_ba_ctxb_none ds1old:d1old_ba_ctxf_none ds1old:d1old_ba_ctxb_none; do
  ds=${pair%%:*}; e=${pair#*:}
  rsync -a --exclude '*.pth' "iwac2:$R/runs/$ds/$e/" runs/$ds/$e/
done
mkdir -p runs/iwac2_logs && rsync -a "iwac2:$R/runs/iwac2_d.log" runs/iwac2_logs/
miss=0
for pair in ds1:d1_s224_ba_ctxf_none:0 ds1:d1_s224_ba_ctxb_none:0 ds2:c_ba_ctxf_none:10 ds2:c_ba_ctxb_none:10 ds1old:d1old_ba_ctxf_none:10 ds1old:d1old_ba_ctxb_none:10; do
  IFS=: read ds e s0 <<< "$pair"
  for s in $(seq $s0 $((s0 + 9))); do for f in 0 1 2 3 4; do
    [ -f runs/$ds/$e/f${f}_seed$s/preds_test.json ] || { echo "missing $e f$f seed$s"; miss=$((miss+1)); }
  done; done
done
echo "PULLED $(date +%T)  missing runs: $miss"
python ctx16.py > runs/ctx16.log 2>&1 && echo "TABLE results/ctx16.md"
echo "PIPELINE_DONE $(date +%T)"
