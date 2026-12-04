"""实验 19 第 7 轮：band ↔ 框一一对应的特征路由（每个 band 格把方向联结后的特征送到它自己的框中心）。细节见 methods/_geo19g.py。arm：band / boxmask。"""
from __future__ import annotations

from methods._geo19g import ARMS, OPTS, build, extra_loss  # noqa: F401
