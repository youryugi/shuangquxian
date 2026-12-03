#!/usr/bin/env bash
# 实验 17 第 5 轮筛选：交叉拟合的图 + 读图器（xfr）。KIND=band|box，seed 的前一半。只看验证集（screen17.py）。
#   cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash xf17.sh > xf17_band.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
KIND="${KIND:-band}"; ARM=$([ $KIND = band ] && echo band || echo boxmask)
R=split_v2_mirror/experiments/revision
echo "START $(date +%T)"
for ds in ds2:c_ ds1old:d1old_; do for s in 10 11 12 13 14; do for f in 0 1 2 3 4; do
  p=exp16_version_a/runs/${ds%%:*}/${ds#*:}ba_ctxbh_$ARM/f${f}_seed$s
  ssh -o BatchMode=yes iwac2 "mkdir -p ~/$R/$p"; rsync -a ~/$R/$p/final.pth iwac2:$R/$p/
done; done; done
echo "MODELS_SYNCED $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R/exp17_attention_box && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; for ds in ds2 ds1old; do for s in 10 11 12 13 14; do for f in 0 1 2 3 4; do echo \"--ds \$ds --fold \$f --seed \$s --kind $KIND\"; done; done; done | xargs -P 12 -L 1 python xfit17.py; cd ../exp1_basic && python run_seeds.py --exps c_ba_xfr_xf$KIND c_ba_xfr_ins$KIND d1old_ba_xfr_xf$KIND d1old_ba_xfr_ins$KIND --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs_screen17 --jobs 12 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > xf17_iwac2_$KIND.log 2>&1 < /dev/null &)"
for s in 0 1 2 3 4; do for f in 0 1 2 3 4; do echo "--ds ds1 --fold $f --seed $s --kind $KIND"; done; done | xargs -P 12 -L 1 python xfit17.py
echo "LOCAL_MAPS_DONE $(date +%T)"
(cd ../exp1_basic && python run_seeds.py --exps d1_s224_ba_xfr_xf$KIND d1_s224_ba_xfr_ins$KIND --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs_screen17 --jobs 12 --workers 1) > xf17_local_train_$KIND.log 2>&1
echo "LOCAL_TRAIN_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/exp17_attention_box/xf17_iwac2_$KIND.log"; do sleep 20; done
rsync -a --exclude '*.pth' --exclude 'cache' "iwac2:$R/exp16_version_a/runs_screen17/" ../exp16_version_a/runs_screen17/
rsync -a "iwac2:$R/exp17_attention_box/xf17_iwac2_$KIND.log" .
echo "SCREEN_DONE $(date +%T)"
