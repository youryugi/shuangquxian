#!/usr/bin/env bash
# 实验 19 第 3 轮训练（数据集 2，seed 10–12，5 折）：fpi224 band / boxmask。IWAC1 seed 10–11，IWAC2 seed 12；每台并行 10 个（实例分支占显存）。
# 2026-12-03 22:20 重新开跑：第一次 IWAC2 与第 2 轮同卡 OOM、IWAC1 卡在等待循环（pgrep 匹配到自己的 shell），全部作废。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
R=split_v2_mirror/experiments/revision
EXPS="c_ba_fpi224_band c_ba_fpi224_boxmask"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $EXPS --seeds 12 --runs ../exp19_fpn_geometry/runs_r2 --jobs 10 --workers 1; echo IWAC2_DONE' > ../exp19_fpn_geometry/run19r3_iwac2.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 10 11 --runs ../exp19_fpn_geometry/runs_r2 --jobs 10 --workers 1) > run19r3_iwac1.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE ~/$R/exp19_fpn_geometry/run19r3_iwac2.log"; do sleep 20; done
for e in $EXPS ${EXPS// /__uniform }__uniform; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/ds2/$e/" runs_r2/ds2/$e/ 2>/dev/null; rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/cache/$e/" runs_r2/cache/$e/ 2>/dev/null; done
N=$(ls runs_r2/ds2/c_ba_fpi224_band/*/metrics.json runs_r2/ds2/c_ba_fpi224_boxmask/*/metrics.json 2>/dev/null | wc -l)
echo "trained runs with metrics: $N/30"
[ "$N" -eq 30 ] && echo "R3_TRAIN_DONE $(date +%T)" || echo "R3_TRAIN_INCOMPLETE $(date +%T)"
