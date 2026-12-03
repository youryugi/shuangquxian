"""abn（实验 17 第 4 轮）：与 abm 相同，只是注意力窗更大（回归框外扩 0.5·边长 + 8 px；abm 是 0.25·边长 + 4 px）。"""
from methods import abm
from methods.abm import ARMS, extra_loss  # noqa: F401


class ABNNet(abm.ABMNet):
    MU_NU = (0.5, 8.0)


def build(arm, seed):
    return abm.build(arm, seed, cls=ABNNet)
