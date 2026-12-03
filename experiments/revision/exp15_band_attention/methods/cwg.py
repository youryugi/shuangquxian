"""cwg = cwa + 逐列损失回传到注意力头（grad_map = True）：按解码的需要训练注意力图。其余与 cwa 完全相同。"""
from __future__ import annotations

import methods.cwa as P

ARMS = P.ARMS
OPTS = P.OPTS
OPTS.update(grad_map=True)
build = P.build
extra_loss = P.extra_loss
