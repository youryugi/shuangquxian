"""实验 19：FPN 多尺度 Region Head（P2 出 112×112 区域图 + P4/P8/P16 深监督），无 Geometry Head。细节见 methods/_geo19.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19 import ARMS, OPTS, GeoNet, extra_loss, make_build  # noqa: F401


class Net(GeoNet):
    FPN, GEO = True, False


build = make_build(Net)
