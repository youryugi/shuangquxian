#!/usr/bin/env bash
# 2026-11-30：run_old.sh 的定框阶段只用了 IWAC1。这里让 IWAC2 从另一头帮算拟合缓存，缓存齐后接管：全部变体同时选参 → 汇总。
set -euo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
R=exp9_mirror/experiments/revision/exp11_ds1_old_annotation
rsync -a --exclude 'fit' runs/cache/ "iwac2:$R/runs/cache/"
rsync -a eval_old.py "iwac2:$R/"
ssh -o BatchMode=yes iwac2 "cd ~/$R && (nohup setsid bash -c 'source ~/miniconda3/etc/profile.d/conda.sh && conda activate gpr && python eval_old.py prefit --reverse --srcs d1old_nl_band d1old_boxmask > runs/prefit_iwac2.log 2>&1' > /dev/null 2>&1 < /dev/null &)"
echo "IWAC2_STARTED $(date +%T)"
until grep -q "prefit done" runs/post.log; do
    ssh -o BatchMode=yes iwac2 "cd ~/$R/runs/cache/fit 2>/dev/null && find . -name '*.json' -mmin +0.25" > runs/.fit_list 2>/dev/null || true
    [ -s runs/.fit_list ] && rsync -a --files-from=runs/.fit_list "iwac2:$R/runs/cache/fit/" runs/cache/fit/ || true
    sleep 10
done
echo "PREFIT_DONE $(date +%T)"
ssh -o BatchMode=yes iwac2 "pkill -f '[e]val_old.py prefit'" || true   # 方括号：不匹配到执行这条命令的 shell 自己
PGID=$(ps -o pgid= -p "$(cat runs/pipeline.pid)" | tr -d ' ' || true)
[ -n "$PGID" ] && kill -TERM -- "-$PGID" || true
sleep 3
python eval_old.py build > runs/build.log 2>&1
python eval_old.py table > /dev/null
echo "TAKEOVER_DONE $(date +%T)"
