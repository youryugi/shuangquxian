#!/usr/bin/env bash
# 实验 16 消融补跑（IWAC1 的 v2 工作副本里运行）：
#   ① 原 concat + box-mask（± fit）：数据集 2 / 数据集 1 旧标注 seed 10–19（数据集 1 新标注 seed 0–9 用实验 12 已有的）
#   ② 读图器 + 不监督 + fit：三个设置，只做后处理（缓存已全部在 IWAC1）
#   cd ~/split_v2_mirror/experiments/revision/exp16_version_a && nohup setsid bash run16b.sh > runs/pipeline_b.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
BOX="c_off_boxmask d1old_off_boxmask"
R=split_v2_mirror/experiments/revision/exp16_version_a
FIT=../exp15_band_attention/fit15.py
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $BOX --seeds 15 16 17 18 19 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && cd ../exp16_version_a && python $FIT prefit --ds ds2 --seeds 15 16 17 18 19 --sources off_boxmask --runs runs --jobs 24 && python $FIT prefit --ds ds1old --seeds 15 16 17 18 19 --sources off_boxmask --runs runs --jobs 24 && echo IWAC2_DONE || echo IWAC2_FAILED' > runs/iwac2_b.log 2>&1 < /dev/null &)"
# ② 不监督 + fit 的预拟合（CPU，与训练并行）
( python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources ba_pbtr_unsup --runs runs --jobs 10 > runs/prefit_unsup_ds1.log 2>&1
  python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources ba_pbtr_unsup --runs runs --jobs 10 > runs/prefit_unsup_ds2.log 2>&1
  python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources ba_pbtr_unsup --runs runs --jobs 10 > runs/prefit_unsup_ds1old.log 2>&1
  echo "UNSUP_PREFIT_DONE $(date +%T)" ) &
UP=$!
(cd ../exp1_basic && python run_seeds.py --exps $BOX --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
echo "LOCAL_TRAIN_DONE $(date +%T)"
python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources off_boxmask --runs runs --jobs 16 > runs/prefit_box_ds2.log 2>&1
python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources off_boxmask --runs runs --jobs 16 > runs/prefit_box_ds1old.log 2>&1
echo "LOCAL_PREFIT_DONE $(date +%T)"
wait $UP
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/runs/iwac2_b.log"; do sleep 30; done
ssh iwac2 "grep -q IWAC2_DONE ~/$R/runs/iwac2_b.log" || echo "IWAC2 FAILED"
rsync -a --exclude '*.pth' "iwac2:$R/runs/ds2/c_off_boxmask/" runs/ds2/c_off_boxmask/
rsync -a --exclude '*.pth' "iwac2:$R/runs/ds1old/d1old_off_boxmask/" runs/ds1old/d1old_off_boxmask/
for e in c_off_boxmask d1old_off_boxmask; do
  rsync -a "iwac2:$R/runs/cache/$e/" runs/cache/$e/
  rsync -a "iwac2:$R/runs/cache/fit/$e/" runs/cache/fit/$e/
done
mkdir -p runs/iwac2_logs && rsync -a "iwac2:$R/runs/iwac2_b.log" runs/iwac2_logs/
miss=0
for s in $(seq 10 19); do for f in 0 1 2 3 4; do
  [ -f runs/ds2/c_off_boxmask/f${f}_seed$s/preds_test.json ] || { echo "missing c_off_boxmask f$f seed$s"; miss=$((miss+1)); }
  [ -f runs/ds1old/d1old_off_boxmask/f${f}_seed$s/preds_test.json ] || { echo "missing d1old_off_boxmask f$f seed$s"; miss=$((miss+1)); }
done; done
echo "PULLED $(date +%T)  missing runs: $miss"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources ba_pbtr_unsup --runs runs > runs/build_b_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources ba_pbtr_unsup off_boxmask --runs runs > runs/build_b_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources ba_pbtr_unsup off_boxmask --runs runs > runs/build_b_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' runs/build_b_*.log | wc -l)/3"
python abl16.py > /dev/null && echo "TABLE results/ablation.md"
echo "PIPELINE_DONE $(date +%T)"
