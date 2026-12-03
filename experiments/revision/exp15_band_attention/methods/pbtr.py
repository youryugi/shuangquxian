"""pbt 的归因对照（R-plain）：只有读图器（MapReader 替换 1 通道 concat），不跑特权教师、不做 KD（teacher=False, kd=False）。
其余（结构、初始化、arm 的含义）与 pbt 完全相同；与 cfi 在 lam_cf = 0 时逐位相同（cfi 实现者核对过）。
用来回答：pbt 的提升来自"有一个专门读图的模块"，还是来自真实 band 当特权信息的教师和蒸馏。"""
from __future__ import annotations

import methods.pbt as P

ARMS = P.ARMS
OPTS = P.OPTS
OPTS.update(teacher=False, kd=False)
build = P.build
extra_loss = P.extra_loss
