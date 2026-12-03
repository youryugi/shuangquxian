"""stc = stp（条带池化的注意力头）+ cld 的 clDice 损失（cl = True）。其余与 stp 完全相同。"""
from __future__ import annotations

import methods.stp as P

ARMS = P.ARMS
OPTS = P.OPTS
OPTS.update(cl=True)
build = P.build
extra_loss = P.extra_loss
