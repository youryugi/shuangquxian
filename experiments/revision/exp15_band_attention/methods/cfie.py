"""cfi 的归因 / 改进变体（第 2a 轮之后定，2026-12-01 05:05；属于看过 cfi 结果后的事后变体，如实报告）：
只做抹除（transplant=False）：只教“抹掉目标的 band，这个目标就该消失”。
其余（结构、初始化、arm 的含义、超参数）与 cfi 完全相同。"""
from __future__ import annotations

import methods.cfi as C

ARMS = C.ARMS
OPTS = C.OPTS
OPTS.update(transplant=False)
build = C.build
extra_loss = C.extra_loss
