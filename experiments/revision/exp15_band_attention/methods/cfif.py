"""cfif（cfi-fair，2026-12-01，cfi 第 2a 轮过了判断规则之后、对抗式核查指出两个对照臂不对等之后定；属于看过 cfi 结果后的对照修正，如实报告）。

结构、初始化、OPTS（lam_cf 等）、编辑的种类和规则、损失、推理与 methods/cfi.py 完全相同，直接复用 cfi 的代码；只改两个对照臂：

  band arm：直接调 cfi.extra_loss(model, b, "band")，不经过任何替换——同一代码路径、同一随机数消耗，与 cfi 的 band arm 逐位相同
    （核对：2 轮冒烟，数据集 2 f0 seed0 与数据集 1 旧标注 f0 seed0，final.pth 与 preds_test.json 的 md5 相同）。

  boxmask arm（修正 1）：cfi 给目标 k 整个（外扩 4 px 的）填实框，含与邻框重叠的部分；多目标图里约一半的擦除会抹掉某个邻居
    > 25% 的区域，而邻居的标签留着（band arm 约 3%）。这里改成互斥的实例区域：外扩 4 px 的框内的框掩码像素，
    落在几个框里时归面积最小的框（与 bc.instance_masks 相同的归属规则，直接调用它）。每个像素至多属于一个目标。
    其余（编辑、资格、幅度、标签）与 cfi 的 boxmask arm 相同。
    核对（数据集 1 旧标注 f0 的 20 张多目标训练图，擦除目标按 cfi boxmask f0 seed0 的预测图定资格、资格内均匀选）：
    擦除抹掉某个邻居自己区域 > 25%（按软掩码 S_k 的质量）的比例 cfi 53% → cfif 5.6%（band arm 6.1%）；
    剩下的来自 cfi 的软掩码 S_k = avgpool3(maxpool3(B_k)) 向外约 2 格的边（三个 arm 都有），硬区域之间的重叠为 0。

  unsup arm（修正 2）：cfi 的 unsup 没有反事实训练（extra_loss 直接返回 0），band 对 unsup 的差里混着"band 监督"和"反事实训练"两样。
    这里给 unsup 同样的反事实训练，但实例区域只来自真值框（Batch.boxes() 的同一函数 bc.boxes_from_targets，从 wh / off / weight
    检测标签反推，每个 arm 都有）：把本图的真值框在 56×56 格上画成填实框的并集（格中心落在框内；数据集的 masks_box 是原图上
    floor / ceil 填实、面积插值后 > 0.5，两者只在框边上差约 1.5%（数据集 1 旧标注）/ 0.5%（数据集 2）的格），再按上面同一条互斥规则
    （外扩 4 px、面积最小的框优先）分给各目标。编辑都作用在 *预测的* 图 m_s 上，与 cfi 完全相同（擦除 / 移植 / 空编辑，
    同样的资格规则，幅度取自 m_s）。trainer 已把 unsup 的掩码置零（train_ba.py：supervised = False → band = 0），
    区域函数不读掩码的取值，并断言它全是 0：unsup arm 拿不到任何 band / 框掩码信息。

实现：boxmask / unsup 两臂在调用 cfi.extra_loss 的这一次里，临时把 cfi 模块里的 instance_regions 换成本文件的互斥区域函数
（_make_edits 按名字在 cfi 模块里查找 instance_regions），出来后恢复；unsup 传给 cfi.extra_loss 的 arm 名字是 "unsup_box"
（cfi.extra_loss 对 arm == "unsup" 直接返回 0，换个名字它才会跑编辑）。cfi.py 本身没有改动。
"""
from __future__ import annotations

import contextlib

import torch

import ba_common as bc
import methods.cfi as C

ARMS = C.ARMS                 # ("band", "boxmask", "unsup")
OPTS = C.OPTS                 # 同一个 dict：超参数与 cfi 相同，--opt 覆盖也同样生效
build = C.build
DILATE = 4.0                  # 与 cfi.instance_regions 的默认外扩相同
_UNSUP_ARM = "unsup_box"      # 传给 cfi.extra_loss 的 arm 名（"unsup" 会被 cfi 直接短路成 0）


def exclusive_box_regions(mask, bx, dilate=DILATE):
    """掩码 mask (1, 56, 56) + 真值框 bx (n, 4) → 互斥的实例区域 (n, 56, 56)：外扩 dilate 的框内的掩码像素，
    落在几个框里时归面积最小的框（bc.instance_masks 的规则：按面积从大到小写 owner，小框后写覆盖大框）。"""
    return bc.instance_masks(mask, bx, dilate)[0]


def filled_boxes(bx, size=bc.G_ATT):
    """真值框 bx (n, 4)（输入坐标）→ 填实框的并集 (1, size, size)（格中心落在框内，不外扩）。只用框，不用任何掩码。"""
    return (bc.box_masks(bx, size, bc.IMG / size, 0.0) > 0).any(0, keepdim=True).float()


def fair_regions(mask, bx, arm, o=OPTS, dilate=DILATE):
    """替换 cfi.instance_regions 的区域函数（只在 boxmask / unsup 两臂的 extra_loss 期间生效；band arm 从不经过这里）。"""
    if arm == "boxmask":
        return exclusive_box_regions(mask, bx, dilate)
    if arm == _UNSUP_ARM:
        assert not bool((mask != 0).any()), "unsup arm 不应拿到任何掩码（trainer 应已置零）"
        return exclusive_box_regions(filled_boxes(bx, mask.shape[-1]).to(mask.device), bx, dilate)
    raise ValueError(f"fair_regions: 不支持的 arm {arm!r}")


@contextlib.contextmanager
def _swap_regions(fn):
    old = C.instance_regions
    C.instance_regions = fn
    try:
        yield
    finally:
        C.instance_regions = old


def extra_loss(model, b, arm):
    if arm == "band":
        return C.extra_loss(model, b, arm)                       # 与 cfi 逐位相同：不做任何替换
    if arm == "boxmask":
        with _swap_regions(fair_regions):
            return C.extra_loss(model, b, "boxmask")
    if arm == "unsup":
        with _swap_regions(fair_regions):
            return C.extra_loss(model, b, _UNSUP_ARM)
    raise ValueError(arm)
