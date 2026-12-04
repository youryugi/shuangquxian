#!/usr/bin/env bash
# 实验 19 第 5 轮：band 引导的特征联结（dva / dga / iva / iso band + dva boxmask），数据集 2，seed 10–12，5 折。IWAC1 seed 10–11，IWAC2 seed 12。
# 训练 → 检查 75 个 run 都有 metrics → fit → 推理消融 + 方向场精度 → 汇总。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
R=split_v2_mirror/experiments/revision
EXPS="c_ba_dva_band c_ba_dga_band c_ba_iva_band c_ba_iso_band c_ba_dva_boxmask"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $EXPS --seeds 12 --runs ../exp19_fpn_geometry/runs_r2 --jobs 12 --workers 1; echo IWAC2_DONE' > ../exp19_fpn_geometry/run19r5_iwac2.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 10 11 --runs ../exp19_fpn_geometry/runs_r2 --jobs 12 --workers 1) > run19r5_iwac1.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE ~/$R/exp19_fpn_geometry/run19r5_iwac2.log"; do sleep 20; done
for e in $EXPS; do for x in "" __uniform __gt; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/ds2/$e$x/" runs_r2/ds2/$e$x/ 2>/dev/null; done; rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/cache/$e/" runs_r2/cache/$e/ 2>/dev/null; done
N=0; for e in $EXPS; do N=$((N + $(ls runs_r2/ds2/$e/*/metrics.json 2>/dev/null | wc -l))); done
echo "trained runs with metrics: $N/75"
if [ "$N" -ne 75 ]; then echo "R5_INCOMPLETE $(date +%T)"; exit 1; fi
SRC="ba_dva_band ba_dga_band ba_iva_band ba_iso_band ba_dva_boxmask"
FIT_DEVICE=cuda python ../exp15_band_attention/fit15.py prefit --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 --jobs 4 > runs_r2/prefit_r5.log 2>&1 || { echo "R5_INCOMPLETE prefit"; exit 1; }
python ../exp15_band_attention/fit15.py build --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 > runs_r2/build_r5.log 2>&1 || { echo "R5_INCOMPLETE build"; exit 1; }
python link19.py ablate --jobs 4 || { echo "R5_INCOMPLETE ablate"; exit 1; }
python link19.py report > /dev/null || { echo "R5_INCOMPLETE report"; exit 1; }
echo "R5_DONE $(date +%T)"
