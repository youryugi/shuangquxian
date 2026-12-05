#!/usr/bin/env bash
# 实验 19 第 1 轮修正（2026-12-03）：box-mask 几何组的翻转判断 bug 修好后，重跑 ogeo_boxmask / fpg_boxmask（三个设置 × 5 折 × 10 seeds），
# 再 fit（只这两个来源）→ 几何导出 → 投票解码 → 汇总 → 设计检查。旧结果在 runs_flipbug/。
# cd ~/split_v2_mirror/experiments/revision/exp19_fpn_geometry && nohup setsid bash run19c.sh > run19c.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp1_basic"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
RS=../exp19_fpn_geometry/runs
R=split_v2_mirror/experiments/revision
A="c_ba_ogeo_boxmask c_ba_fpg_boxmask d1old_ba_ogeo_boxmask d1old_ba_fpg_boxmask"; C="d1_s224_ba_ogeo_boxmask d1_s224_ba_fpg_boxmask"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; python run_seeds.py --exps $A --seeds 15 16 17 18 19 --runs $RS --jobs 16 --workers 1 && python run_seeds.py --exps $C --seeds 5 6 7 8 9 --runs $RS --jobs 16 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > ../exp19_fpn_geometry/run19c_iwac2.log 2>&1 < /dev/null &)"
python run_seeds.py --exps $A --seeds 10 11 12 13 14 --runs $RS --jobs 16 --workers 1 > ../exp19_fpn_geometry/run19c_iwac1.log 2>&1
python run_seeds.py --exps $C --seeds 0 1 2 3 4 --runs $RS --jobs 16 --workers 1 >> ../exp19_fpn_geometry/run19c_iwac1.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/exp19_fpn_geometry/run19c_iwac2.log"; do sleep 30; done
ssh iwac2 "tail -1 ~/$R/exp19_fpn_geometry/run19c_iwac2.log"
for d in ds2 ds1old ds1; do rsync -a "iwac2:$R/exp19_fpn_geometry/runs/$d/" $RS/$d/; done
rsync -a "iwac2:$R/exp19_fpn_geometry/runs/cache/" $RS/cache/
echo "TRAIN_DONE $(date +%T)"
cd ../exp19_fpn_geometry
SRC="ba_ogeo_boxmask ba_fpg_boxmask"; FIT=../exp15_band_attention/fit15.py
FIT_DEVICE=cuda python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs --jobs 4 > runs/prefit_c_ds2.log 2>&1 || echo "PREFIT_FAILED ds2"
FIT_DEVICE=cuda python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs --jobs 4 > runs/prefit_c_ds1old.log 2>&1 || echo "PREFIT_FAILED ds1old"
FIT_DEVICE=cuda python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs --jobs 4 > runs/prefit_c_ds1.log 2>&1 || echo "PREFIT_FAILED ds1"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 5 6 7 8 9 --sources $SRC --runs runs > runs/build_c_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_c_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 15 16 17 18 19 --sources $SRC --runs runs > runs/build_c_ds1old.log 2>&1 &
python geo19.py export --jobs 6 || echo EXPORT_FAILED
wait
echo "FIT_DONE $(date +%T) builds: $(grep -h 'build done' runs/build_c_*.log | wc -l)/3"
python geo19.py quality --jobs 24 > /dev/null || echo QUALITY_FAILED
python geo19.py decode --jobs 30 > runs/decode_c.log 2>&1 || echo DECODE_FAILED
python report19.py > /dev/null || echo REPORT_FAILED
python check19.py --jobs 30 > check19.log 2>&1 || echo CHECK_FAILED
echo "R1C_DONE $(date +%T)"
