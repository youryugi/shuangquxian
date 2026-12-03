#!/usr/bin/env bash
# 实验 17 第 8 轮筛选（只看验证集）：提高 band 图质量的变体（cld / stp / stc），band arm，seed 的前一半，三个设置；训练后做 fit（含旁路版作参照；prefit 用 GPU 版）。用法：M="sft sfa" bash screen17c.sh
# cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash screen17c.sh > screen17c.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
M="${M:-cld stp stc}"; ARM="${ARM:-band}"; RS=runs_screen17
R=split_v2_mirror/experiments/revision/exp16_version_a
A=""; B=""; C=""; SRC="ba_ctxbh_$ARM"; for m in $M; do A="$A c_ba_${m}_$ARM"; B="$B d1old_ba_${m}_$ARM"; C="$C d1_s224_ba_${m}_$ARM"; SRC="$SRC ba_${m}_$ARM"; done
TAG=$(echo $M | tr ' ' '_')
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $A $B --seeds 10 11 12 13 14 --runs ../exp16_version_a/$RS --jobs 16 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > screen17_$TAG.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $C --seeds 0 1 2 3 4 --runs ../exp16_version_a/$RS --jobs 16 --workers 1) > screen17_local_$TAG.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/screen17_$TAG.log"; do sleep 20; done
ssh iwac2 "tail -1 ~/$R/screen17_$TAG.log"
rsync -a --exclude '*.pth' "iwac2:$R/$RS/" $RS/
echo "TRAIN_DONE $(date +%T)"
# 参照：旁路版 band 的 run 和缓存（实验 16 的 runs）链接进来，和变体一起做 fit
for ds in ds1 ds2 ds1old; do
  pre=$([ $ds = ds1 ] && echo d1_s224_ || ([ $ds = ds2 ] && echo c_ || echo d1old_))
  e=${pre}ba_ctxbh_$ARM
  mkdir -p $RS/$ds $RS/cache
  [ -e $RS/$ds/$e ] || ln -s "$(pwd)/runs/$ds/$e" $RS/$ds/$e
  [ -e $RS/cache/$e ] || ln -s "$(pwd)/runs/cache/$e" $RS/cache/$e
done
FIT=../exp15_band_attention/fit15.py
FIT_DEVICE=cuda python $FIT prefit --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds2.log 2>&1
FIT_DEVICE=cuda python $FIT prefit --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds1old.log 2>&1
FIT_DEVICE=cuda python $FIT prefit --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs $RS --jobs 4 > $RS/prefit_${TAG}_ds1.log 2>&1
echo "PREFIT_DONE $(date +%T)"
python $FIT build --ds ds1 --seeds 0 1 2 3 4 --sources $SRC --runs $RS > $RS/build_${TAG}_ds1.log 2>&1 &
python $FIT build --ds ds2 --seeds 10 11 12 13 14 --sources $SRC --runs $RS > $RS/build_${TAG}_ds2.log 2>&1 &
python $FIT build --ds ds1old --seeds 10 11 12 13 14 --sources $SRC --runs $RS > $RS/build_${TAG}_ds1old.log 2>&1 &
wait
echo "builds done: $(grep -h 'build done' $RS/build_${TAG}_*.log | wc -l)/3"
echo "SCREEN_DONE $(date +%T)"
