#!/usr/bin/env bash
# 实验 19 第 7 轮：bcr（band ↔ 框一一对应的特征路由）band / boxmask，数据集 2，seed 10–12，5 折。等第 6 轮结束（看 run19r6.log 的结束标记）再开跑。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
R=split_v2_mirror/experiments/revision
until grep -qE "^R6_DONE|R6_INCOMPLETE" run19r6.log; do sleep 30; done
EXPS="c_ba_bcr_band c_ba_bcr_boxmask"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $EXPS --seeds 12 --runs ../exp19_fpn_geometry/runs_r2 --jobs 10 --workers 1; echo IWAC2_DONE' > ../exp19_fpn_geometry/run19r7_iwac2.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 10 11 --runs ../exp19_fpn_geometry/runs_r2 --jobs 12 --workers 1) > run19r7_iwac1.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE ~/$R/exp19_fpn_geometry/run19r7_iwac2.log"; do sleep 20; done
for e in $EXPS; do for x in "" __uniform __gt; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/ds2/$e$x/" runs_r2/ds2/$e$x/ 2>/dev/null; done; rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/cache/$e/" runs_r2/cache/$e/ 2>/dev/null; done
N=0; for e in $EXPS; do N=$((N + $(ls runs_r2/ds2/$e/*/metrics.json 2>/dev/null | wc -l))); done
echo "trained runs with metrics: $N/30"
if [ "$N" -ne 30 ]; then echo "R7_INCOMPLETE $(date +%T)"; exit 1; fi
SRC="ba_bcr_band ba_bcr_boxmask"
FIT_DEVICE=cuda python ../exp15_band_attention/fit15.py prefit --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 --jobs 4 > runs_r2/prefit_r7.log 2>&1 || { echo "R7_INCOMPLETE prefit"; exit 1; }
python ../exp15_band_attention/fit15.py build --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 > runs_r2/build_r7.log 2>&1 || { echo "R7_INCOMPLETE build"; exit 1; }
python bcr19.py ablate --jobs 4 || { echo "R7_INCOMPLETE ablate"; exit 1; }
python bcr19.py report > /dev/null || { echo "R7_INCOMPLETE report"; exit 1; }
echo "R7_DONE $(date +%T)"
