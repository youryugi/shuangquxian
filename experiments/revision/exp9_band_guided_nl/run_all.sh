#!/usr/bin/env bash
# 实验 9 全流程（IWAC1）：seed 0–2（早看一眼）→ seed 3–4；seed 5–9 在 IWAC2 的镜像里跑（run_iwac2.sh），这里等它跑完拉回来
# → 汇总 → 拟合定框。已完成的 run 自动跳过。两台机器同配置逐位相同（2026-11-30 抽查 3 个 run）。
#   mkdir -p runs && nohup setsid bash run_all.sh > runs/pipeline.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/pipeline.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
cd ../exp1_basic
EXPS=$(python -c "import run_seeds as r; print(' '.join(e for e,v in r.EXPS.items() if len(v)>2 and 'exp9' in v[2] and not e.startswith(('d1_', 'd1old_', 'c_strict_'))))")
check() {
    for e in $EXPS; do for f in 0 1 2 3 4; do for s in "$@"; do
        test -f "../exp9_band_guided_nl/runs/ds2/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
    done; done; done
}
train() {
    python run_seeds.py --exps $EXPS --seeds "$@" --runs ../exp9_band_guided_nl/runs --jobs 10 --workers 1
    check "$@"
}
train 0 1 2
(cd ../exp9_band_guided_nl && python eval_nl.py table --seeds 0 1 2 --out summary3 > /dev/null && echo "PILOT_DONE $(date +%T)")
train 3 4
echo "LOCAL_DONE $(date +%T)"
REMOTE=exp9_mirror/experiments/revision/exp9_band_guided_nl/runs
until ssh -o BatchMode=yes iwac2 "grep -qE 'ALL_DONE|QUEUE_FAILED' ~/$REMOTE/queue.log"; do sleep 30; done
rsync -a "iwac2:$REMOTE/ds2/" ../exp9_band_guided_nl/runs/ds2/
rsync -a "iwac2:$REMOTE/cache/" ../exp9_band_guided_nl/runs/cache/
mkdir -p ../exp9_band_guided_nl/runs/iwac2_logs
rsync -a --include 'log_*.txt' --include '*.log' --exclude '*' "iwac2:$REMOTE/" ../exp9_band_guided_nl/runs/iwac2_logs/
check 0 1 2 3 4 5 6 7 8 9
cd ../exp9_band_guided_nl
echo "TRAIN_DONE $(date +%T)"
python eval_nl.py table > /dev/null
echo "TABLE_DONE $(date +%T)"
python eval_nl.py post > runs/post.log 2>&1
python eval_nl.py fit > /dev/null
echo "PIPELINE_DONE $(date +%T)"
