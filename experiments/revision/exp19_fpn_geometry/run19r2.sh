#!/usr/bin/env bash
# 实验 19 第 2 轮（数据集 2，seed 10–12，5 折）：fpr224（FPN 加 224 层）/ fpd224（+ 距离场几何头，band / boxmask）。
# 参照（orig none / band、fpr band、fpg band）链接第 1 轮的 run 和缓存；fit 在 seed 10–12 上重新选参（只在 runs_r2 里）。
# cd ~/split_v2_mirror/experiments/revision/exp19_fpn_geometry && nohup setsid bash run19r2.sh > run19r2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
R=split_v2_mirror/experiments/revision
mkdir -p runs_r2/ds2 runs_r2/cache/fit
for a in orig_none orig_band orig_boxmask fpr_band fpg_band; do
  mkdir -p runs_r2/ds2/c_ba_$a runs_r2/cache/c_ba_$a
  for f in 0 1 2 3 4; do for s in 10 11 12; do
    ln -sfn ../../../runs/ds2/c_ba_$a/f${f}_seed$s runs_r2/ds2/c_ba_$a/f${f}_seed$s
    [ -d runs/cache/c_ba_$a/f${f}_seed$s ] && ln -sfn ../../../runs/cache/c_ba_$a/f${f}_seed$s runs_r2/cache/c_ba_$a/f${f}_seed$s
  done; done
  [ -d runs/ds2/c_ba_${a}__uniform ] && { mkdir -p runs_r2/ds2/c_ba_${a}__uniform; for f in 0 1 2 3 4; do for s in 10 11 12; do ln -sfn ../../../runs/ds2/c_ba_${a}__uniform/f${f}_seed$s runs_r2/ds2/c_ba_${a}__uniform/f${f}_seed$s; done; done; }
  [ -d runs/cache/fit/c_ba_$a ] && ln -sfn ../../../runs/cache/fit/c_ba_$a runs_r2/cache/fit/c_ba_$a
done
EXPS="c_ba_fpr224_band c_ba_fpd224_band c_ba_fpd224_boxmask"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "mkdir -p ~/$R/exp19_fpn_geometry && cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $EXPS --seeds 12 --runs ../exp19_fpn_geometry/runs_r2 --jobs 16 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > ../exp19_fpn_geometry/run19r2_iwac2.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 10 11 --runs ../exp19_fpn_geometry/runs_r2 --jobs 16 --workers 1) > run19r2_iwac1.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/exp19_fpn_geometry/run19r2_iwac2.log"; do sleep 20; done
ssh iwac2 "tail -1 ~/$R/exp19_fpn_geometry/run19r2_iwac2.log"
for e in $EXPS ${EXPS// /__uniform }__uniform; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/ds2/$e/" runs_r2/ds2/$e/ 2>/dev/null; rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/cache/$e/" runs_r2/cache/$e/ 2>/dev/null; done
echo "TRAIN_DONE $(date +%T) runs: $(ls -d runs_r2/ds2/c_ba_fp?224_*[a-z]/f*_seed1[0-2] | wc -l)/45"
SRC="ba_orig_band ba_fpr_band ba_fpg_band ba_fpr224_band ba_fpd224_band ba_fpd224_boxmask"
FIT_DEVICE=cuda python ../exp15_band_attention/fit15.py prefit --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 --jobs 4 > runs_r2/prefit.log 2>&1 || echo PREFIT_FAILED
python ../exp15_band_attention/fit15.py build --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 > runs_r2/build.log 2>&1 || echo BUILD_FAILED
python report19r2.py > /dev/null || echo REPORT_FAILED
echo "R2_DONE $(date +%T)"
