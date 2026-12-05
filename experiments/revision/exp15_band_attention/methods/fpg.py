"""实验 19：FPN 多尺度 Region Head + Geometry Head（接 P4）。细节见 methods/_geo19.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19 import ARMS, OPTS, GeoNet, extra_loss, make_build  # noqa: F401


class Net(GeoNet):
    FPN, GEO = True, True


build = make_build(Net)
