"""pbst 去掉特权教师和蒸馏（teacher=False, kd=False）：读图器（pbtr）+ bst 的 band 追踪层。
第 2b 轮之后定（2026-12-01 07:36，事后的简化 / 归因变体，如实报告）。其余与 pbst 完全相同。
回答：pbst 过关是否需要真实 band 当特权教师；第 3a 轮已见 pbt 的网络直接输出不需要（pbtr ≈ pbt）。"""
from __future__ import annotations

import methods.pbst as P

ARMS = P.ARMS
OPTS = P.OPTS
OPTS.update(teacher=False, kd=False)
build = P.build
extra_loss = P.extra_loss
