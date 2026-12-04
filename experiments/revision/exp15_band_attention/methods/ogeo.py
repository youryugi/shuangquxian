"""实验 19：原注意力头（f3，56×56）+ Geometry Head（接 f3）。细节见 methods/_geo19.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19 import ARMS, OPTS, GeoNet, extra_loss, make_build  # noqa: F401


class Net(GeoNet):
    FPN, GEO = False, True


build = make_build(Net)
