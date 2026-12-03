"""cwq = cwa + 实例项（content = True）：发射项加 q_c · k(i, j) / √d，让每个目标有自己的逐列分布（q 零初始化）。其余与 cwa 完全相同。"""
from __future__ import annotations

import methods.cwa as P

ARMS = P.ARMS
OPTS = P.OPTS
OPTS.update(content=True)
build = P.build
extra_loss = P.extra_loss
