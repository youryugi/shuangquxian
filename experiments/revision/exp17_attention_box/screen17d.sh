#!/usr/bin/env bash
# 实验 17 第 10 轮筛选（只看验证集）：ema / adp（band arm，seed 的前一半，三个设置）+ 推理时翻转平均（ctxbh / ema / adp 各一份），再做 fit（prefit 用 GPU）。
# cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash screen17d.sh > screen17d.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
M="ema adp"; ARM=band; RS=runs_screen17; TAG=ema_adp
R=split_v2_mirror/experiments/revision/exp16_version_a
A=""; B=""; C=""; for m in $M; do A="$A c_ba_${m}_$ARM"; B="$B d1old_ba_${m}_$ARM"; C="$C d1_s224_ba_${m}_$ARM"; done
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $A $B --seeds 10 11 12 13 14 --runs ../exp16_version_a/$RS --jobs 16 --workers 1 && cd ../exp17_attention_box && python tta17.py --methods $M && echo IWAC2_DONE || echo IWAC2_FAILED' > screen17_$TAG.log 2>&1 < /dev/null &)"
(cd ../exp17_attention_box && python tta17.py --methods ctxbh) > screen17_local_$TAG.log 2>&1 &
(cd ../exp1_basic && python run_seeds.py --exps $C --seeds 0 1 2 3 4 --runs ../exp16_version_a/$RS --jobs 16 --workers 1) >> screen17_local_train_$TAG.log 2>&1
wait
(cd ../exp17_attention_box && python tta17.py --methods $M) >> screen17_local_$TAG.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/screen17_$TAG.log"; do sleep 20; done
ssh iwac2 "tail -2 ~/$R/screen17_$TAG.log"; grep TTA_DONE screen17_local_$TAG.log
rsync -a --exclude '*.pth' "iwac2:$R/$RS/" $RS/
echo "TRAIN_DONE $(date +%T)"
SRC="ba_ctxbhT_$ARM"; for m in $M; do SRC="$SRC ba_${m}_$ARM ba_${m}T_$ARM"; done
FIT=../exp15_band_attention/fit15.py
FIT_DEVICE=cuda python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds2.log 2>&1 || echo "PREFIT_FAILED ds2"
FIT_DEVICE=cuda python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds1old.log 2>&1 || echo "PREFIT_FAILED ds1old"
FIT_DEVICE=cuda python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds1.log 2>&1 || echo "PREFIT_FAILED ds1"
echo "PREFIT_DONE $(date +%T)"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs $RS > $RS/build_${TAG}_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs $RS > $RS/build_${TAG}_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs $RS > $RS/build_${TAG}_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' $RS/build_${TAG}_*.log | wc -l)/3"
echo "SCREEN_DONE $(date +%T)"
