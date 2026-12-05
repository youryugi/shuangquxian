"""实验 19 第 5 轮：固定网格对照（同样的采样点、按 band 加权，不按方向、不按实例）。细节见 methods/_geo19e.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19e import ARMS, OPTS, LinkNet, extra_loss, make_build  # noqa: F401


class Net(LinkNet):
    DIR, VOTE = False, False


build = make_build(Net)
