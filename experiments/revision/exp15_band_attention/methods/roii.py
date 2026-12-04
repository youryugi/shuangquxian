"""实验 19 第 4 轮（阶段一）：ROI band 头 + 逐实例监督（ROI 里这个目标自己的 M_i）。两组网络完全相同，只换 ROI 头的目标。细节见 methods/_geo19d.py。arm：band。"""
from __future__ import annotations

from methods._geo19d import ARMS, OPTS, RoiNet, extra_loss, make_build  # noqa: F401


class Net(RoiNet):
    TARGET = "instance"


build = make_build(Net)
