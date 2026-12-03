#!/usr/bin/env bash
# 实验 16 全流程（IWAC1 的 v2 工作副本里运行）：
#   cd ~/split_v2_mirror/experiments/revision/exp16_version_a && mkdir -p runs && nohup setsid bash run16.sh > runs/pipeline.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
DS1A="d1_s224_ba_pbtr_band d1_s224_ba_pbtr_boxmask d1_s224_ba_pbtr_unsup"
NEW="c_ba_pbtr_band c_ba_pbtr_boxmask c_ba_pbtr_unsup d1old_ba_pbtr_band d1old_ba_pbtr_boxmask d1old_ba_pbtr_unsup c_off_none c_off_band d1old_off_none d1old_off_band"
SRC_A="ba_pbtr_band ba_pbtr_boxmask"; SRC_B="ba_pbtr_band ba_pbtr_boxmask off_band"
R=split_v2_mirror/experiments/revision/exp16_version_a
FIT=../exp15_band_attention/fit15.py
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && mkdir -p runs && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $DS1A --seeds 5 6 7 8 9 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && python run_seeds.py --exps $NEW --seeds 15 16 17 18 19 --runs ../exp16_version_a/runs --jobs 12 --workers 1 && cd ../exp16_version_a && python $FIT prefit --ds ds1 --seeds 5 6 7 8 9 --sources $SRC_A --runs runs --jobs 12 && python $FIT prefit --ds ds2 --seeds 15 16 17 18 19 --sources $SRC_B --runs runs --jobs 12 && python $FIT prefit --ds ds1old --seeds 15 16 17 18 19 --sources $SRC_B --runs runs --jobs 12 && echo IWAC2_DONE || echo IWAC2_FAILED' > runs/iwac2.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $DS1A --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
(cd ../exp1_basic && python run_seeds.py --exps $NEW --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs --jobs 12 --workers 1)
echo "LOCAL_TRAIN_DONE $(date +%T)"
python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 --sources $SRC_A --runs runs --jobs 12 > runs/prefit_ds1.log 2>&1
python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources $SRC_B --runs runs --jobs 12 > runs/prefit_ds2.log 2>&1
python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources $SRC_B --runs runs --jobs 12 > runs/prefit_ds1old.log 2>&1
echo "LOCAL_PREFIT_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/runs/iwac2.log"; do sleep 30; done
ssh iwac2 "grep -q IWAC2_DONE ~/$R/runs/iwac2.log" || echo "IWAC2 FAILED"
for d in ds1 ds2 ds1old; do rsync -a --exclude '*.pth' "iwac2:$R/runs/$d/" runs/$d/; done
rsync -a "iwac2:$R/runs/cache/" runs/cache/
rsync -a "iwac2:$R/runs/iwac2.log" "iwac2:$R/runs/run_seeds.log" runs/iwac2_logs/ 2>/dev/null || (mkdir -p runs/iwac2_logs && rsync -a "iwac2:$R/runs/iwac2.log" runs/iwac2_logs/)
echo "PULLED $(date +%T)  failed local: $(grep -cE 'rc=[1-9]' runs/run_seeds.log)  iwac2: $(ssh iwac2 "grep -cE 'rc=[1-9]' ~/$R/runs/run_seeds.log")"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC_A --runs runs > runs/build_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC_B --runs runs > runs/build_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC_B --runs runs > runs/build_ds1old.log 2>&1 &
wait
grep -h "build done" runs/build_*.log | wc -l
python eval16.py > /dev/null && echo "TABLE results/a.md"
echo "PIPELINE_DONE $(date +%T)"
