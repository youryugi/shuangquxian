#!/usr/bin/env bash
# 在 IWAC2 的镜像（~/exp9_mirror，由 IWAC1 rsync 过去）里跑一部分 seed；结果由 IWAC1 的 run_all.sh 拉回。
#   nohup setsid bash run_iwac2.sh 6 7 8 9 > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p runs
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
cd ../exp1_basic
EXPS=$(python -c "import run_seeds as r; print(' '.join(e for e,v in r.EXPS.items() if len(v)>2 and 'exp9' in v[2] and not e.startswith(('d1_', 'd1old_', 'c_strict_'))))")
python run_seeds.py --exps $EXPS --seeds "$@" --runs ../exp9_band_guided_nl/runs --jobs 10 --workers 1 > ../exp9_band_guided_nl/runs/queue.log 2>&1 \
    || echo QUEUE_FAILED >> ../exp9_band_guided_nl/runs/queue.log
