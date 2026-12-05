"""实验 19 第 5 轮：方向场 + 同实例亲和度引导的特征联结。细节见 methods/_geo19e.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19e import ARMS, OPTS, LinkNet, extra_loss, make_build  # noqa: F401


class Net(LinkNet):
    DIR, VOTE = True, True


build = make_build(Net)
