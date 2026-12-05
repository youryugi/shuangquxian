#!/usr/bin/env bash
# 实验 19 第 1 轮：多尺度 Region Head（FPN）× Geometry Head，2×2 + box-mask 对照 + 参照（orig band / boxmask / none）。
# 三个设置 × 5 折 × 10 seeds（数据集 2 / 数据集 1 旧标注 seed 10–19，数据集 1 新标注 0–9，与实验 16 相同）；
# 前一半 seed 在 IWAC1、后一半在 IWAC2；训练完拉回 IWAC1，fit（prefit 用 GPU）。
# cd ~/split_v2_mirror/experiments/revision/exp19_fpn_geometry && nohup setsid bash run19.sh > run19.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp1_basic"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
RS=../exp19_fpn_geometry/runs
R=split_v2_mirror/experiments/revision
ARMS="orig_band orig_boxmask orig_none ogeo_band ogeo_boxmask fpr_band fpr_boxmask fpg_band fpg_boxmask"
FIT_ARMS="orig_band orig_boxmask ogeo_band ogeo_boxmask fpr_band fpr_boxmask fpg_band fpg_boxmask"
A=""; B=""; C=""; for a in $ARMS; do A="$A c_ba_$a"; B="$B d1old_ba_$a"; C="$C d1_s224_ba_$a"; done
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $A $B --seeds 15 16 17 18 19 --runs $RS --jobs 16 --workers 1 && python run_seeds.py --exps $C --seeds 5 6 7 8 9 --runs $RS --jobs 16 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > ../exp19_fpn_geometry/run19_iwac2.log 2>&1 < /dev/null &)"
python run_seeds.py --exps $A $B --seeds 10 11 12 13 14 --runs $RS --jobs 16 --workers 1 > ../exp19_fpn_geometry/run19_iwac1.log 2>&1
python run_seeds.py --exps $C --seeds 0 1 2 3 4 --runs $RS --jobs 16 --workers 1 >> ../exp19_fpn_geometry/run19_iwac1.log 2>&1
echo "IWAC1_TRAIN_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/exp19_fpn_geometry/run19_iwac2.log"; do sleep 30; done
ssh iwac2 "tail -1 ~/$R/exp19_fpn_geometry/run19_iwac2.log"
rsync -a "iwac2:$R/exp19_fpn_geometry/runs/" $RS/        # 权重也拉回（几何投票解码要用）
echo "TRAIN_DONE $(date +%T)"
cd ../exp19_fpn_geometry
SRC=""; for a in $FIT_ARMS; do SRC="$SRC ba_$a"; done
FIT=../exp15_band_attention/fit15.py
FIT_DEVICE=cuda python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs --jobs 4 > runs/prefit_ds2.log 2>&1 || echo "PREFIT_FAILED ds2"
FIT_DEVICE=cuda python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs --jobs 4 > runs/prefit_ds1old.log 2>&1 || echo "PREFIT_FAILED ds1old"
FIT_DEVICE=cuda python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs --jobs 4 > runs/prefit_ds1.log 2>&1 || echo "PREFIT_FAILED ds1"
echo "PREFIT_DONE $(date +%T)"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs > runs/build_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' runs/build_*.log | wc -l)/3"
echo "ALL_DONE $(date +%T)"
