#!/usr/bin/env bash
# 实验 13 全流程（IWAC1，v2 工作副本 ~/split_v2_mirror 里运行）：先等实验 12 跑完，再
# IWAC1 seed 0–4 / IWAC2 seed 5–9（run_ev_iwac2.sh）训练 → 判断依据 → 拟合缓存 → 拉回 → 选参 → 汇总。
#   cd ~/split_v2_mirror/experiments/revision/exp13_band_evidence && mkdir -p runs && nohup setsid bash run_ev.sh > runs/pipeline.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/pipeline.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
source ./arms.sh
until grep -qE "PIPELINE_(DONE|FAILED)" ../exp12_split_v2/runs/pipeline.log 2>/dev/null; do sleep 30; done
grep -q PIPELINE_DONE ../exp12_split_v2/runs/pipeline.log || { echo "exp12 failed, not starting"; echo PIPELINE_FAILED; exit 1; }
echo "START $(date +%T)"
ssh -o BatchMode=yes iwac2 "cd ~/split_v2_mirror/experiments/revision/exp13_band_evidence && mkdir -p runs && (nohup setsid bash run_ev_iwac2.sh > runs/iwac2.log 2>&1 < /dev/null &)"
cd ../exp1_basic
python run_seeds.py --exps $NEW_DS2 $NEW_DS1 --seeds 0 1 2 3 4 --runs ../exp13_band_evidence/runs --jobs 10 --workers 1
echo "LOCAL_TRAIN_DONE $(date +%T)"
cd ../exp13_band_evidence
python evidence.py --runs runs --exps $NEW_DS2 $NEW_DS1 --seeds 0 1 2 3 4 > runs/evidence_new.log 2>&1
python evidence.py --runs ../exp12_split_v2/runs --exps $REF_EV --seeds 0 1 2 3 4 > runs/evidence_ref.log 2>&1
python eval_ev.py prefit --ds ds2 --seeds 0 1 2 3 4 > runs/prefit_ds2.log 2>&1
python eval_ev.py prefit --ds ds1 --seeds 0 1 2 3 4 > runs/prefit_ds1.log 2>&1
echo "LOCAL_DONE $(date +%T)"
R=split_v2_mirror/experiments/revision
until ssh -o BatchMode=yes iwac2 "grep -qE 'IWAC2_DONE|IWAC2_FAILED' ~/$R/exp13_band_evidence/runs/iwac2.log"; do sleep 20; done
ssh -o BatchMode=yes iwac2 "grep -q IWAC2_DONE ~/$R/exp13_band_evidence/runs/iwac2.log" || { echo "IWAC2 failed"; echo PIPELINE_FAILED; exit 1; }
for d in ds2 ds1 cache; do rsync -a --exclude '*.pth' "iwac2:$R/exp13_band_evidence/runs/$d/" runs/$d/; done
rsync -a --include '*/' --include 'evidence.json' --exclude '*' "iwac2:$R/exp12_split_v2/runs/" ../exp12_split_v2/runs/
mkdir -p runs/iwac2_logs && rsync -a --include '*.log' --include 'log_*.txt' --exclude '*' "iwac2:$R/exp13_band_evidence/runs/" runs/iwac2_logs/
echo "PULLED $(date +%T)"
for e in $NEW_DS2 $NEW_DS1; do
    case $e in d1_*) ds=ds1;; *) ds=ds2;; esac
    for f in 0 1 2 3 4; do for s in 0 1 2 3 4 5 6 7 8 9; do
        test -f "runs/$ds/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
        test -f "runs/$ds/$e/f${f}_seed$s/evidence.json" || { echo "missing evidence: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
    done; done
done
python eval_ev.py build --ds ds2 > runs/build_ds2.log 2>&1 &
python eval_ev.py build --ds ds1 > runs/build_ds1.log 2>&1 &
wait
grep -q "build done" runs/build_ds2.log && grep -q "build done" runs/build_ds1.log
python eval_ev.py table > /dev/null
echo "PIPELINE_DONE $(date +%T)"
