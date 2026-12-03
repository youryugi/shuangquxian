"""sfa = sft 的对照（tau = 0）：只把二值化去掉（目标 = 每格被 band 覆盖的面积比例），不加距离坡度。其余与 sft 完全相同。"""
from __future__ import annotations

import methods.sft as P

ARMS = P.ARMS
OPTS = P.OPTS
OPTS.update(tau=0.0)
build = P.build
extra_loss = P.extra_loss
