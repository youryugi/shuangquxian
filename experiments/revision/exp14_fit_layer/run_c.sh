#!/usr/bin/env bash
# 实验 14 主设置（数据集 2，框中心正样本 c_）在本机的预览：seed 0–4，v2 划分（shared/datasets_v2，prepare_v2.py 导出）。
#   bash run_c.sh > runs/pipeline_c.log 2>&1
# 1. 等参照组（c_off_none / c_off_band / c_off_boxmask，run_seeds.py 另行启动）跑完，再补跑失败的
# 2. 检查 1：--lam-fit 0 与 c_off_band f0 seed0 逐位相同，不通过就停
# 3. 训练 c_fl_band / c_fl_boxmask；同时给参照组定框
# 4. 给拟合层组定框（另算 fl_band 的全软推理，参考）→ 选参 → 出表（results/c_s5.md）
set -uo pipefail
cd "$(dirname "$0")"
PY=/c/Users/79152/.conda/envs/gpr/python.exe
HERE=$(pwd -W 2>/dev/null || pwd)
DATA=$HERE/../shared/datasets_v2
SEEDS="0 1 2 3 4"
REF="c_off_none c_off_band c_off_boxmask"

until tail -1 runs/run_seeds.log 2>/dev/null | grep -q '^ALL_DONE'; do sleep 30; done
(cd ../exp1_basic && $PY -X utf8 run_seeds.py --exps $REF --seeds $SEEDS --runs $HERE/runs --datasets $DATA --jobs 2 --workers 1) || { echo PIPELINE_FAILED; exit 1; }
echo "REF_DONE $(date +%T)"

mkdir -p runs_check
test -f runs_check/ds2/check1/f0_seed0/metrics.json || $PY -X utf8 train_fl.py --data $DATA/ds2_f0_s100_hbatbox --arm band --pos center --exp check1 --lam-fit 0 --seed 0 \
    --runs runs_check --fold-in-path --workers 1 > runs_check/check1.log 2>&1 || { echo PIPELINE_FAILED; exit 1; }
$PY -X utf8 check.py same --a runs_check/ds2/check1/f0_seed0 --b runs/ds2/c_off_band/f0_seed0 || { echo "CHECK1_FAILED"; echo PIPELINE_FAILED; exit 1; }
echo "CHECK1_PASSED $(date +%T)"

$PY -X utf8 eval_fl.py fit --prefix c_ --seeds $SEEDS --sources off_band off_boxmask > runs/fit_ref_c.log 2>&1 &
(cd ../exp1_basic && $PY -X utf8 run_seeds.py --exps c_fl_band c_fl_boxmask --seeds $SEEDS --runs $HERE/runs --datasets $DATA --jobs 2 --workers 1)
(cd ../exp1_basic && $PY -X utf8 run_seeds.py --exps c_fl_band c_fl_boxmask --seeds $SEEDS --runs $HERE/runs --datasets $DATA --jobs 2 --workers 1) || { echo PIPELINE_FAILED; exit 1; }
wait
echo "FL_DONE $(date +%T)"
for e in $REF c_fl_band c_fl_boxmask; do for f in 0 1 2 3 4; do for s in $SEEDS; do
    test -f runs/ds2/$e/f${f}_seed$s/metrics.json || { echo "missing run: $e f$f seed$s"; echo PIPELINE_FAILED; exit 1; }
done; done; done

$PY -X utf8 eval_fl.py fit --prefix c_ --seeds $SEEDS > runs/fit_c.log 2>&1 || { echo PIPELINE_FAILED; exit 1; }
$PY -X utf8 eval_fl.py softfit --prefix c_ --seeds $SEEDS --sources fl_band > runs/softfit_c.log 2>&1 || { echo PIPELINE_FAILED; exit 1; }
$PY -X utf8 eval_fl.py build --prefix c_ --seeds $SEEDS > runs/build_c.log 2>&1 || { echo PIPELINE_FAILED; exit 1; }
$PY -X utf8 eval_fl.py table --prefix c_ --seeds $SEEDS > /dev/null || { echo PIPELINE_FAILED; exit 1; }
echo "PIPELINE_DONE $(date +%T)"
