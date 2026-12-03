#!/usr/bin/env bash
# 实验 16 补充：band 旁路输出（ctxbh：ctxb 检测通路 + 不喂给检测头的注意力头）+ fit，arm band / boxmask / boxarc，三个设置。
#   cd ~/split_v2_mirror/experiments/revision/exp16_version_a && nohup setsid bash run16e.sh > runs/pipeline_e.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
DS1="d1_s224_ba_ctxbh_band d1_s224_ba_ctxbh_boxmask d1_s224_ba_ctxbh_boxarc"
NEW="c_ba_ctxbh_band c_ba_ctxbh_boxmask c_ba_ctxbh_boxarc d1old_ba_ctxbh_band d1old_ba_ctxbh_boxmask d1old_ba_ctxbh_boxarc"
SRC="ba_ctxbh_band ba_ctxbh_boxmask ba_ctxbh_boxarc"
R=split_v2_mirror/experiments/revision/exp16_version_a
FIT=../exp15_band_attention/fit15.py
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 5 6 7 8 9 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && python run_seeds.py --exps $NEW --seeds 15 16 17 18 19 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && cd ../exp16_version_a && python $FIT prefit --ds ds1 --seeds 5 6 7 8 9 --sources $SRC --runs runs --jobs 24 && python $FIT prefit --ds ds2 --seeds 15 16 17 18 19 --sources $SRC --runs runs --jobs 24 && python $FIT prefit --ds ds1old --seeds 15 16 17 18 19 --sources $SRC --runs runs --jobs 24 && echo IWAC2_DONE || echo IWAC2_FAILED' > runs/iwac2_e.log 2>&1 < /dev/null &)"
# 复现检查：ctxb.py 拆函数后，c_ba_ctxb_none seed 10 五折应与已有 run 逐位相同
(cd ../exp1_basic && python run_seeds.py --exps c_ba_ctxb_none --seeds 10 --runs ../exp16_version_a/runs_check --jobs 5 --workers 1 > /dev/null 2>&1; echo "CHECK_TRAINED $(date +%T)") &
CK=$!
(cd ../exp1_basic && python run_seeds.py --exps $DS1 --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
(cd ../exp1_basic && python run_seeds.py --exps $NEW --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
echo "LOCAL_TRAIN_DONE $(date +%T)"
wait $CK
for f in 0 1 2 3 4; do
  a=$(md5sum < runs_check/ds2/c_ba_ctxb_none/f${f}_seed10/preds_test.json | cut -c1-10)
  b=$(md5sum < runs/ds2/c_ba_ctxb_none/f${f}_seed10/preds_test.json | cut -c1-10)
  echo "REPRO f$f $a $b $([ "$a" = "$b" ] && echo SAME || echo DIFF)"
done
python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs runs --jobs 16 > runs/prefit_e_ds1.log 2>&1
python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs runs --jobs 16 > runs/prefit_e_ds2.log 2>&1
python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs runs --jobs 16 > runs/prefit_e_ds1old.log 2>&1
echo "LOCAL_PREFIT_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/runs/iwac2_e.log"; do sleep 30; done
ssh iwac2 "grep -q IWAC2_DONE ~/$R/runs/iwac2_e.log" || echo "IWAC2 FAILED"
for ds in ds1 ds2 ds1old; do
  pre=$([ $ds = ds1 ] && echo d1_s224_ || ([ $ds = ds2 ] && echo c_ || echo d1old_))
  for arm in band boxmask boxarc; do
    e=${pre}ba_ctxbh_$arm
    for x in "$e" "${e}__uniform" "${e}__gt"; do rsync -a --exclude '*.pth' "iwac2:$R/runs/$ds/$x/" runs/$ds/$x/; done
    rsync -a "iwac2:$R/runs/cache/$e/" runs/cache/$e/
    rsync -a "iwac2:$R/runs/cache/fit/$e/" runs/cache/fit/$e/
  done
done
mkdir -p runs/iwac2_logs && rsync -a "iwac2:$R/runs/iwac2_e.log" runs/iwac2_logs/
miss=0
for ds in ds1 ds2 ds1old; do
  pre=$([ $ds = ds1 ] && echo d1_s224_ || ([ $ds = ds2 ] && echo c_ || echo d1old_)); s0=$([ $ds = ds1 ] && echo 0 || echo 10)
  for arm in band boxmask boxarc; do for s in $(seq $s0 $((s0 + 9))); do for f in 0 1 2 3 4; do
    [ -f runs/$ds/${pre}ba_ctxbh_$arm/f${f}_seed$s/preds_test.json ] || { echo "missing ${pre}ba_ctxbh_$arm f$f seed$s"; miss=$((miss+1)); }
  done; done; done
done
echo "PULLED $(date +%T)  missing runs: $miss"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs > runs/build_e_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_e_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_e_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' runs/build_e_*.log | wc -l)/3"
python bh16.py > runs/bh16.log 2>&1 && echo "TABLE results/bh16.md"
echo "PIPELINE_DONE $(date +%T)"
