"""实验 19 第 2 轮：FPN 加 224 层（f1），Region Head 在 224×224 上输出，无几何头。细节见 methods/_geo19b.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19b import ARMS, OPTS, GeoNet2, extra_loss, make_build  # noqa: F401


class Net(GeoNet2):
    DIST = False


build = make_build(Net)
