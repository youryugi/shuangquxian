#!/usr/bin/env bash
# 实验 8：训练 → 汇总 → 拟合定框。已完成的 run 自动跳过。
#   mkdir -p runs && nohup setsid bash run_all.sh 0 1 2 > runs/pipeline.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/pipeline.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
SEEDS="${*:-0 1 2}"
cd ../exp1_basic
EXPS=$(python -c "import run_seeds as r; print(' '.join(e for e,v in r.EXPS.items() if len(v)>2 and 'exp8' in v[2]))")
python run_seeds.py --exps $EXPS --seeds $SEEDS --runs ../exp8_fusion_path/runs --jobs 10 --workers 1
for e in $EXPS; do for f in 0 1 2 3 4; do for s in $SEEDS; do
    test -f "../exp8_fusion_path/runs/ds2/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
done; done; done
cd ../exp8_fusion_path
echo "TRAIN_DONE $(date +%T)"
python eval_path.py table --seeds $SEEDS
python eval_path.py post --seeds $SEEDS > runs/post.log 2>&1
python eval_path.py fit --seeds $SEEDS
echo "PIPELINE_DONE $(date +%T)"
