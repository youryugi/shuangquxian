#!/usr/bin/env bash
# 实验 17 第 7 轮筛选（只看验证集）：cwa / cwg，band arm，seed 的前一半，三个设置；训练后在各自机器上换读出方式重新推理验证集。
# cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && M="cwa cwg" nohup setsid bash screen17b.sh > screen17b.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
M="${M:-cwa cwg}"; ARM="${ARM:-band}"
R=split_v2_mirror/experiments/revision/exp16_version_a
A=""; B=""; C=""; for m in $M; do for a in $ARM; do A="$A c_ba_${m}_$a"; B="$B d1old_ba_${m}_$a"; C="$C d1_s224_ba_${m}_$a"; done; done
TAG=$(echo $M | tr ' ' '_')
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $A $B --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs_screen17 --jobs 12 --workers 1 && cd ../exp17_attention_box && python reinfer17.py --methods $M && echo IWAC2_DONE || echo IWAC2_FAILED' > screen17_$TAG.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $C --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs_screen17 --jobs 12 --workers 1) > screen17_local_$TAG.log 2>&1
(cd ../exp17_attention_box && python reinfer17.py --methods $M) >> screen17_local_$TAG.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/screen17_$TAG.log"; do sleep 20; done
ssh iwac2 "tail -2 ~/$R/screen17_$TAG.log"
rsync -a --exclude '*.pth' --exclude 'cache' "iwac2:$R/runs_screen17/" runs_screen17/
echo "SCREEN_DONE $(date +%T)"
