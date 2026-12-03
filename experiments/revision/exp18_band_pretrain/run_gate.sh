#!/bin/bash
# 实验 18 门槛实验的队列（IWAC1，10 个并行）。先跑零样本（阶段 A），再跑域内参照 / 微调 / 合并训练（阶段 B）。
#   bash run_gate.sh            # seeds 0–4
cd "$(dirname "$0")"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate gpr
SEEDS="${SEEDS:-0 1 2 3 4}"
P="${P:-10}"
mkdir -p logs
DS2=$(for k in 0 1 2 3 4; do echo -n "ds2_f${k}_s100_hbatbox "; done)
run() {   # 已有 result.json 的 run 跳过
  local arm=$1 tag=$2; shift 2
  [ -f "runs/$arm/$tag/result.json" ] && return 0
  python -X utf8 gate.py --arm "$arm" "$@" > "logs/${arm}_${tag}.log" 2>&1 || echo "rc=$? $arm $tag" >> logs/failed.txt
}
export -f run

# 阶段 A：只在 ds1 上训练 band，ds2 五折验证集零样本
A=()
for s in $SEEDS; do
  A+=("run zs_pipe seed$s --seed $s --src ds1_f0_s100_hbatbox:train,val,test:pipe --eval $DS2")
  A+=("run zs_all seed$s --seed $s --src ds1_f0_s100_hbatbox:train,val,test:all --eval $DS2")
  A+=("run zs_rebar seed$s --seed $s --src ds1_f0_s100_hbatbox:train,val,test:rebar --eval $DS2")
  A+=("run zs_old seed$s --seed $s --src ds1old_f0_s100_hbatbox:train,val,test:all --eval $DS2")
done
printf '%s\n' "${A[@]}" | xargs -P "$P" -I{} bash -c "{}"
echo "STAGE_A_DONE $(date)"

# 阶段 B：ds2 第 k 折训练集（只算 band 损失）→ 同折验证集
B=()
for s in $SEEDS; do for k in 0 1 2 3 4; do
  D="ds2_f${k}_s100_hbatbox"; T="f${k}_seed$s"; C="--seed $s --fold-tag $k --eval $D --eval-phases val,train"
  B+=("run in_ds2 $T $C --src $D:train:all")
  for src in pipe all old; do
    B+=("run ft_$src $T $C --src $D:train:all --init runs/zs_$src/seed$s/final.pth")
  done
  B+=("run joint_pipe $T $C --src $D:train:all ds1_f0_s100_hbatbox:train,val,test:pipe")
done; done
printf '%s\n' "${B[@]}" | xargs -P "$P" -I{} bash -c "{}"
echo "STAGE_B_DONE $(date)"
[ -f logs/failed.txt ] && cat logs/failed.txt
echo "GATE_DONE"
