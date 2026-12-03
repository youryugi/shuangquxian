"""cfi 的归因 / 改进变体（第 2a 轮之后定，2026-12-01 05:05；属于看过 cfi 结果后的事后变体，如实报告）：
只做移植 / 空编辑（erase=False）：只教“没有回波支撑的 band 不能凭空出检测”，不教“没有 band 就没有检测”。
其余（结构、初始化、arm 的含义、超参数）与 cfi 完全相同。"""
from __future__ import annotations

import methods.cfi as C

ARMS = C.ARMS
OPTS = C.OPTS
OPTS.update(erase=False)
build = C.build
extra_loss = C.extra_loss
