#!/usr/bin/env bash
# 实验 17：abx 三个 arm，三个设置。cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash run17.sh > pipeline.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
ARMS="${ARMS:-band boxmask unsup}"; M="${M:-abx}"
DS1=""; NEW=""; for a in $ARMS; do DS1="$DS1 d1_s224_ba_${M}_$a"; NEW="$NEW c_ba_${M}_$a d1old_ba_${M}_$a"; done
R=split_v2_mirror/experiments/revision/exp16_version_a
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $NEW --seeds 15 16 17 18 19 --runs ../exp16_version_a/runs --jobs ${JOBS:-10} --workers 1 && python run_seeds.py --exps $DS1 --seeds 5 6 7 8 9 --runs ../exp16_version_a/runs --jobs ${JOBS:-10} --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > runs/iwac2_17_$M.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $NEW --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs --jobs ${JOBS:-10} --workers 1)
(cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs --jobs ${JOBS:-10} --workers 1)
echo "LOCAL_TRAIN_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/runs/iwac2_17_$M.log"; do sleep 30; done
ssh iwac2 "grep -q IWAC2_DONE ~/$R/runs/iwac2_17_$M.log" || echo "IWAC2 FAILED"
for ds in ds1 ds2 ds1old; do
  pre=$([ $ds = ds1 ] && echo d1_s224_ || ([ $ds = ds2 ] && echo c_ || echo d1old_))
  for a in $ARMS; do e=${pre}ba_${M}_$a
    for x in "$e" "${e}__uniform" "${e}__gt"; do rsync -a --exclude '*.pth' "iwac2:$R/runs/$ds/$x/" runs/$ds/$x/ 2>/dev/null; done
    rsync -a "iwac2:$R/runs/cache/$e/" runs/cache/$e/
  done
done
echo "PIPELINE_DONE $(date +%T)"
