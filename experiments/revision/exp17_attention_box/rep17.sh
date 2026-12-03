#!/usr/bin/env bash
# 实验 17 第 9 轮：pbst 对无注意力 baseline 的新 seed 复现（seed 30–39，三个设置）。先跑 pbst band + baseline，再跑 pbst box-mask（次要）。
# cd ~/split_v2_mirror/experiments/revision/exp17_attention_box && nohup setsid bash rep17.sh > rep17.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../exp16_version_a"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr
RS=runs_rep17; J=${JOBS:-14}
R=split_v2_mirror/experiments/revision/exp16_version_a
MAIN="c_ba_pbst_band d1old_ba_pbst_band d1_s224_ba_pbst_band c_off_none d1old_off_none d1_s224_off_none"
SEC="c_ba_pbst_boxmask d1old_ba_pbst_boxmask d1_s224_ba_pbst_boxmask"
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate gpr; cd ../exp1_basic && python run_seeds.py --exps $MAIN --seeds 35 36 37 38 39 --runs ../exp16_version_a/$RS --jobs $J --workers 1 && echo IWAC2_MAIN_DONE && python run_seeds.py --exps $SEC --seeds 35 36 37 38 39 --runs ../exp16_version_a/$RS --jobs $J --workers 1 && echo IWAC2_DONE || echo IWAC2_FAILED' > rep17_iwac2.log 2>&1 < /dev/null &)"
sync_back() { rsync -a --exclude '*.pth' "iwac2:$R/$RS/" $RS/; }
(cd ../exp1_basic && python run_seeds.py --exps $MAIN --seeds 30 31 32 33 34 --runs ../exp16_version_a/$RS --jobs $J --workers 1) > rep17_local_main.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_MAIN_DONE|IWAC2_FAILED' ~/$R/rep17_iwac2.log"; do sleep 20; done
sync_back
echo "MAIN_DONE $(date +%T)"
(cd ../exp1_basic && python run_seeds.py --exps $SEC --seeds 30 31 32 33 34 --runs ../exp16_version_a/$RS --jobs $J --workers 1) > rep17_local_sec.log 2>&1
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/rep17_iwac2.log"; do sleep 20; done
ssh iwac2 "tail -1 ~/$R/rep17_iwac2.log"
sync_back
echo "ALL_DONE $(date +%T)"
