"""实验 19 第 2 轮：FPN 加 224 层 + 距离场 Geometry Head（到中心线的截断距离，L1，只作训练监督）。细节见 methods/_geo19b.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19b import ARMS, OPTS, GeoNet2, extra_loss, make_build  # noqa: F401


class Net(GeoNet2):
    DIST = True


build = make_build(Net)
