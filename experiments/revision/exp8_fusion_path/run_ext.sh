#!/usr/bin/env bash
# 实验 8 第 2 步：过线的结构（框中心正样本的 ①③）补到 10 seeds + 不监督对照。已完成的 run 自动跳过。
#   nohup setsid bash run_ext.sh > runs/ext.log 2>&1 &
set -euo pipefail
trap 'echo PIPELINE_FAILED' ERR
cd "$(dirname "$0")"
echo $$ > runs/ext.pid
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
EXPS="c_early_band c_early_boxmask c_early_unsup c_early_oracle c_nlattn_band c_nlattn_boxmask c_nlattn_unsup"
SEEDS="0 1 2 3 4 5 6 7 8 9"
cd ../exp1_basic
python run_seeds.py --exps $EXPS --seeds $SEEDS --runs ../exp8_fusion_path/runs --jobs 10 --workers 1
for e in $EXPS; do for f in 0 1 2 3 4; do for s in $SEEDS; do
    test -f "../exp8_fusion_path/runs/ds2/$e/f${f}_seed$s/metrics.json" || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
done; done; done
cd ../exp8_fusion_path
echo "TRAIN_DONE $(date +%T)"
python eval_path.py table --seeds $SEEDS --pos c --variants orig early nlattn --out summary10
while kill -0 "$(cat runs/pipeline.pid)" 2>/dev/null; do sleep 30; done      # 等第 1 步的拟合定框跑完
python eval_path.py post --seeds $SEEDS --pos c --variants orig early nlattn > runs/post10.log 2>&1
python eval_path.py fit --seeds $SEEDS --pos c --variants orig early nlattn --out fit10
echo "PIPELINE_DONE $(date +%T)"
