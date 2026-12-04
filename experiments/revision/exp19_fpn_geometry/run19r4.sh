#!/usr/bin/env bash
# 实验 19 第 4 轮（阶段一）：并集 vs 逐实例监督（roiu / roii，ROI band 头），数据集 2，seed 10–12，5 折。IWAC1 seed 10–11，IWAC2 seed 12。
# 训练 → 检查 30 个 run 都有 metrics → fit（全图注意力图）→ ROI 导出 → 掩码定框 → 汇总。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
R=split_v2_mirror/experiments/revision
EXPS="c_ba_roiu_band c_ba_roii_band"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $EXPS --seeds 12 --runs ../exp19_fpn_geometry/runs_r2 --jobs 10 --workers 1; echo IWAC2_DONE' > ../exp19_fpn_geometry/run19r4_iwac2.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $EXPS --seeds 10 11 --runs ../exp19_fpn_geometry/runs_r2 --jobs 12 --workers 1) > run19r4_iwac1.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE ~/$R/exp19_fpn_geometry/run19r4_iwac2.log"; do sleep 20; done
for e in $EXPS ${EXPS// /__uniform }__uniform ${EXPS// /__gt }__gt; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/ds2/$e/" runs_r2/ds2/$e/ 2>/dev/null; done
for e in $EXPS; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs_r2/cache/$e/" runs_r2/cache/$e/ 2>/dev/null; done
N=$(ls runs_r2/ds2/c_ba_roiu_band/*/metrics.json runs_r2/ds2/c_ba_roii_band/*/metrics.json 2>/dev/null | wc -l)
echo "trained runs with metrics: $N/30"
if [ "$N" -ne 30 ]; then echo "R4_INCOMPLETE $(date +%T)"; exit 1; fi
SRC="ba_roiu_band ba_roii_band"
FIT_DEVICE=cuda python ../exp15_band_attention/fit15.py prefit --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 --jobs 4 > runs_r2/prefit_r4.log 2>&1 || { echo "R4_INCOMPLETE prefit"; exit 1; }
python ../exp15_band_attention/fit15.py build --ds ds2 --seeds 10 11 12 --sources $SRC --runs runs_r2 > runs_r2/build_r4.log 2>&1 || { echo "R4_INCOMPLETE build"; exit 1; }
python roi19.py export --jobs 4 || { echo "R4_INCOMPLETE export"; exit 1; }
python roi19.py decode --jobs 16 || { echo "R4_INCOMPLETE decode"; exit 1; }
python roi19.py report > /dev/null || { echo "R4_INCOMPLETE report"; exit 1; }
echo "R4_DONE $(date +%T)"
