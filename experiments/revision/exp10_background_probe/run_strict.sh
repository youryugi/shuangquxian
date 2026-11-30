#!/usr/bin/env bash
# 实验 10 第 2 步：c_strict_* 训练（IWAC1 seed 0–4，IWAC2 镜像 seed 5–9）→ 拉回 → 探针 → 汇总。
#   nohup setsid bash run_strict.sh > runs/strict.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/strict.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
EXPS="c_strict_band c_strict_boxmask c_strict_unsup"
R9=../exp9_band_guided_nl/runs
REMOTE=exp9_mirror/experiments/revision/exp9_band_guided_nl/runs
ssh -o BatchMode=yes iwac2 "cd ~/exp9_mirror/experiments/revision/exp1_basic && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate gpr && (python run_seeds.py --exps $EXPS --seeds 5 6 7 8 9 --runs ../exp9_band_guided_nl/runs --jobs 10 --workers 1 > ../exp9_band_guided_nl/runs/queue_strict.log 2>&1 || echo QUEUE_FAILED >> ../exp9_band_guided_nl/runs/queue_strict.log)' > /dev/null 2>&1 < /dev/null &)"
cd ../exp1_basic
python run_seeds.py --exps $EXPS --seeds 0 1 2 3 4 --runs $R9 --jobs 10 --workers 1
echo "LOCAL_DONE $(date +%T)"
until ssh -o BatchMode=yes iwac2 "grep -qE 'ALL_DONE|QUEUE_FAILED' ~/$REMOTE/queue_strict.log"; do sleep 20; done
for e in $EXPS; do
    rsync -a "iwac2:$REMOTE/ds2/$e/" "$R9/ds2/$e/"
    rsync -a "iwac2:$REMOTE/cache/$e/" "$R9/cache/$e/"
    for f in 0 1 2 3 4; do for s in 0 1 2 3 4 5 6 7 8 9; do
        test -f "$R9/ds2/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
    done; done
done
cd ../exp10_background_probe
echo "TRAIN_DONE $(date +%T)"
python probe.py infer --arms strict_band strict_boxmask strict_unsup
python probe.py saliency --arms strict_band strict_boxmask strict_unsup
python probe.py eval > /dev/null
(cd ../exp9_band_guided_nl && python eval_nl.py table --out summary_strict > /dev/null)
echo "PIPELINE_DONE $(date +%T)"
