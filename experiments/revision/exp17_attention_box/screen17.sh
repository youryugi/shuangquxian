#!/usr/bin/env bash
# 实验 17 筛选（只看验证集）：band arm，seed 的前一半，三个设置。M="abm abn" bash screen17.sh → runs 写在 exp16_version_a/runs_screen17
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
M="${M:-abm abn}"; ARM="${ARM:-band}"
R=split_v2_mirror/experiments/revision/exp16_version_a
A=""; B=""; C=""; for m in $M; do for a in $ARM; do A="$A c_ba_${m}_$a"; B="$B d1old_ba_${m}_$a"; C="$C d1_s224_ba_${m}_$a"; done; done
TAG=$(echo $M | tr ' ' '_')
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $A $B --seeds 10 11 12 13 14 --runs ../exp16_version_a/runs_screen17 --jobs 12 --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > screen17_$TAG.log 2>&1 < /dev/null &)"
(cd ../exp1_basic && python run_seeds.py --exps $C --seeds 0 1 2 3 4 --runs ../exp16_version_a/runs_screen17 --jobs 12 --workers 1) > screen17_local_$TAG.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/screen17_$TAG.log"; do sleep 20; done
rsync -a --exclude '*.pth' --exclude 'cache' "iwac2:$R/runs_screen17/" runs_screen17/
echo "SCREEN_DONE $(date +%T)"
