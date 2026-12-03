#!/usr/bin/env bash
# 训练队列（两台机器共用）：臂列表文件里的每个臂 × 5 折 × 给定的 seed，P 个并行，然后算这些 seed 的拟合缓存。
#   bash train_queue.sh arms_r3.txt 0 1 2 3 4
# 臂列表每行：<exp 名> <arm> <aux> <aux-lam 或 -> <aux-bn>
set -uo pipefail
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate gpr
P="${P:-10}"
ARMS=$1; shift
TAG=$(basename "$ARMS" .txt)
mkdir -p runs_aux/logs
rm -f "runs_aux/logs/failed_$TAG.txt"
one() {   # exp arm aux lam bn fold seed tag
  local exp=$1 arm=$2 aux=$3 lam=$4 bn=$5 f=$6 s=$7 tag=$8
  [ -f "runs_aux/ds2/$exp/f${f}_seed$s/metrics.json" ] && return 0
  local extra=""; [ "$lam" != "-" ] && extra="--aux-lam $lam"
  python -X utf8 train_aux.py --data ../shared/datasets/ds2_f${f}_s100_hbatbox --arm $arm --aux $aux $extra --aux-bn $bn --seed $s \
      --exp $exp --fold-in-path --runs runs_aux > "runs_aux/logs/${exp}_f${f}_seed$s.log" 2>&1 || echo "rc=$? $exp f$f seed$s" >> "runs_aux/logs/failed_$tag.txt"
}
export -f one
J=()
for s in "$@"; do for f in 0 1 2 3 4; do
  while read -r exp arm aux lam bn; do
    [ -z "$exp" ] && continue
    J+=("one $exp $arm $aux $lam $bn $f $s $TAG")
  done < "$ARMS"
done; done
printf '%s\n' "${J[@]}" | xargs -P "$P" -I{} bash -c "{}"
echo "TRAIN_DONE $(date +%T)"
SRC=$(awk '$2 != "none" {print $1}' "$ARMS" | tr '\n' ' ')
python -X utf8 eval_aux.py prefit --sources $SRC --seeds "$@" > "runs_aux/prefit_${TAG}_$(hostname).log" 2>&1
ok=1
grep -q "prefit done" "runs_aux/prefit_${TAG}_$(hostname).log" || ok=0
[ -f "runs_aux/logs/failed_$TAG.txt" ] && ok=0
[ $ok = 1 ] && echo "QUEUE_DONE $(date +%T)" || echo "QUEUE_FAILED $(date +%T)"
