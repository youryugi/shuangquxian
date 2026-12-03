#!/usr/bin/env bash
# 实验 16 补充 ①：伪 band（由框反推，masks_boxarc）监督 + fit，原 concat（orig）和读图器（pbtr）各一组，三个设置，seed 与主判断相同。
#   先在 IWAC1 的 v2 工作副本里跑 make_boxarc_masks.py；然后
#   cd ~/split_v2_mirror/experiments/revision/exp16_version_a && nohup setsid bash run16c.sh > runs/pipeline_c.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
DS1="d1_s224_ba_orig_boxarc d1_s224_ba_pbtr_boxarc"
NEW="c_ba_orig_boxarc c_ba_pbtr_boxarc d1old_ba_orig_boxarc d1old_ba_pbtr_boxarc"
SRC="ba_orig_boxarc ba_pbtr_boxarc"
R=split_v2_mirror/experiments/revision/exp16_version_a
D=split_v2_mirror/experiments/revision/shared/datasets
FIT=../exp15_band_attention/fit15.py
echo "START $(date +%T)"
for ds in ds2 ds1 ds1old; do for f in 0 1 2 3 4; do
  rsync -a --delete ~/$D/${ds}_f${f}_s100_hbatbox/masks_boxarc/ iwac2:$D/${ds}_f${f}_s100_hbatbox/masks_boxarc/
done; done
echo "MASKS_SYNCED $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 5 6 7 8 9 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && python run_seeds.py --exps $NEW --seeds 15 16 17 18 19 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && cd ../exp16_version_a && python $FIT prefit --ds ds1 --seeds 5 6 7 8 9 --sources $SRC --runs runs --jobs 24 && python $FIT prefit --ds ds2 --seeds 15 16 17 18 19 --sources $SRC --runs runs --jobs 24 && python $FIT prefit --ds ds1old --seeds 15 16 17 18 19 --sources $SRC --runs runs --jobs 24 && echo IWAC2_DONE || echo IWAC2_FAILED' > runs/iwac2_c.log 2>&1 < /dev/null &)"
# 复现检查：改完 train_ba.py 后，orig band seed 0 应与实验 15 的 c_ba_orig_band 逐位相同（单独的 runs 目录）
(cd ../exp1_basic && python run_seeds.py --exps c_ba_orig_band --seeds 0 --runs ../exp16_version_a/runs_check --jobs 5 --workers 1 > /dev/null 2>&1; echo "CHECK_TRAINED $(date +%T)") &
CK=$!
(cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
(cd ../exp1_basic && python run_seeds.py --exps $NEW --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
echo "LOCAL_TRAIN_DONE $(date +%T)"
wait $CK
for f in 0 1 2 3 4; do
  a=$(md5sum < runs_check/ds2/c_ba_orig_band/f${f}_seed0/preds_test.json | cut -c1-10)
  b=$(md5sum < ../exp15_band_attention/runs/ds2/c_ba_orig_band/f${f}_seed0/preds_test.json | cut -c1-10)
  echo "REPRO f$f $a $b $([ "$a" = "$b" ] && echo SAME || echo DIFF)"
done
python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs runs --jobs 16 > runs/prefit_c_ds1.log 2>&1
python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs runs --jobs 16 > runs/prefit_c_ds2.log 2>&1
python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs runs --jobs 16 > runs/prefit_c_ds1old.log 2>&1
echo "LOCAL_PREFIT_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/runs/iwac2_c.log"; do sleep 30; done
ssh iwac2 "grep -q IWAC2_DONE ~/$R/runs/iwac2_c.log" || echo "IWAC2 FAILED"
for pair in ds1:d1_s224_ba_orig_boxarc ds1:d1_s224_ba_pbtr_boxarc ds2:c_ba_orig_boxarc ds2:c_ba_pbtr_boxarc ds1old:d1old_ba_orig_boxarc ds1old:d1old_ba_pbtr_boxarc; do
  ds=${pair%%:*}; e=${pair#*:}
  for x in "$e" "${e}__uniform" "${e}__gt"; do
    rsync -a --exclude '*.pth' "iwac2:$R/runs/$ds/$x/" runs/$ds/$x/
  done
  rsync -a "iwac2:$R/runs/cache/$e/" runs/cache/$e/
  rsync -a "iwac2:$R/runs/cache/fit/$e/" runs/cache/fit/$e/
done
mkdir -p runs/iwac2_logs && rsync -a "iwac2:$R/runs/iwac2_c.log" runs/iwac2_logs/
miss=0
for pair in ds1:d1_s224_ba_orig_boxarc:0 ds1:d1_s224_ba_pbtr_boxarc:0 ds2:c_ba_orig_boxarc:10 ds2:c_ba_pbtr_boxarc:10 ds1old:d1old_ba_orig_boxarc:10 ds1old:d1old_ba_pbtr_boxarc:10; do
  IFS=: read ds e s0 <<< "$pair"
  for s in $(seq $s0 $((s0 + 9))); do for f in 0 1 2 3 4; do
    [ -f runs/$ds/$e/f${f}_seed$s/preds_test.json ] || { echo "missing $e f$f seed$s"; miss=$((miss+1)); }
  done; done
done
echo "PULLED $(date +%T)  missing runs: $miss"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs > runs/build_c_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_c_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_c_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' runs/build_c_*.log | wc -l)/3"
echo "PIPELINE_DONE $(date +%T)"
