#!/usr/bin/env bash
# 实验 19 预览：等 IWAC1 的数据集 2 / 数据集 1 旧标注 seed 10–14（9 组 × 2 × 5 折 × 5 = 450 个 run）跑完，先做 fit + 投票解码 + 汇总。
# 完整的 run19.sh / run19b.sh 不受影响（之后会用 10 seeds 重新选参、覆盖 chosen.json）。
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
until [ "$(ls runs/ds2/c_ba_*/f*_seed1[0-4]/run_info.json runs/ds1old/d1old_ba_*/f*_seed1[0-4]/run_info.json 2>/dev/null | grep -v '__' | wc -l)" -ge 450 ]; do sleep 30; done
echo "TRAIN_PEEK_DONE $(date +%T)"
SRC=""; for a in orig_band orig_boxmask ogeo_band ogeo_boxmask fpr_band fpr_boxmask fpg_band fpg_boxmask; do SRC="$SRC ba_$a"; done
FIT=../exp15_band_attention/fit15.py
for ds in ds2 ds1old; do FIT_DEVICE=cuda python $FIT prefit --ds $ds --seeds 10 11 12 13 14 --sources $SRC --runs runs --jobs 4 > runs/prefit_peek_$ds.log 2>&1 || echo "PREFIT_FAILED $ds"; done
python $FIT build --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs runs > runs/build_peek_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs runs > runs/build_peek_ds1old.log 2>&1 &
PEEK=1 python geo19.py export --jobs 4 || echo EXPORT_FAILED
wait
echo "FIT_DONE $(date +%T)"
PEEK=1 python geo19.py quality --jobs 16 > /dev/null || echo QUALITY_FAILED
PEEK=1 python geo19.py decode --jobs 16 || echo DECODE_FAILED
PEEK=1 python report19.py > /dev/null || echo REPORT_FAILED
echo "PEEK_DONE $(date +%T)"
