"""实验 19 第 5 轮：只有方向场（沿预测切线方向采样聚合，没有同实例亲和度）。细节见 methods/_geo19e.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19e import ARMS, OPTS, LinkNet, extra_loss, make_build  # noqa: F401


class Net(LinkNet):
    DIR, VOTE = True, False


build = make_build(Net)
