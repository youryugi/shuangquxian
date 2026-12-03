#!/usr/bin/env bash
# 把实验 15 的代码（和 run_seeds.py）同步到两台机器的 v2 工作副本 ~/split_v2_mirror（不碰 runs / results）。
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
for host in local iwac2; do
    for d in exp15_band_attention exp16_version_a exp17_attention_box exp13_band_evidence exp5_signal_edit; do
        src="$REPO/experiments/revision/$d"
        if [ $host = local ]; then dst="$HOME/split_v2_mirror/experiments/revision/"; else dst="iwac2:split_v2_mirror/experiments/revision/"; fi
        rsync -a --exclude 'runs*' --exclude 'results' --exclude '__pycache__' --exclude 'edited' --exclude 'models' "$src" "$dst"
    done
    if [ $host = local ]; then dst="$HOME/split_v2_mirror/experiments/revision/exp1_basic/"; else dst="iwac2:split_v2_mirror/experiments/revision/exp1_basic/"; fi
    rsync -a "$REPO/experiments/revision/exp1_basic/run_seeds.py" "$dst"
done
md5sum "$REPO/experiments/revision/exp15_band_attention/train_ba.py" ~/split_v2_mirror/experiments/revision/exp15_band_attention/train_ba.py | cut -c1-12
ssh iwac2 'md5sum split_v2_mirror/experiments/revision/exp15_band_attention/train_ba.py' | cut -c1-12
