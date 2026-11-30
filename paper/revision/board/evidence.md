# 实验卡：用来撑说法、回意见的手段

数字只在这里写一次。实验有新结果时，改对应的卡，引用它的中文段落会自动标 ⚠️。

**数据集编号和投稿版相反**：数据集 1 = 投稿版的主数据集（Roboflow，318 张）；数据集 2 = 投稿版的第二数据集（Mojahid），现在是主数据集。

状态：有结果 / 进行中 / 未做。结果都是暂定的，方法还可能改。F1 均为 IoU 0.5；“10/0/0”= 10 个 seed 胜 / 平 / 负。

## E01 数据来源与分组划分
- 状态: 进行中
- 来源: [splits](../../../data/splits/README.md)

数据集 2 全部 131 张原图、222 个目标，按来源分组 5 折，不筛选。划分已完成，论文里的来源说明还没写。

## E02 主结果：band + fit
- 状态: 有结果
- 来源: [实验汇总 §0](../../../experiments/revision/README.md)

数据集 2：baseline 0.472 → band + fit 0.585 ± 0.019，+0.112 [+0.093, +0.132]，10/0/0；AP50 +0.170。

## E03 只看 attention fusion
- 状态: 有结果
- 来源: [实验汇总 §2](../../../experiments/revision/README.md)

fusion 比 baseline +0.023（8/0/2）。band 监督对 box-mask 监督 −0.008（n.s.），对不监督 +0.006（n.s.）。fusion 这一步分不出“几何形状”的作用。

## E04 固定测试集 + 递增训练集
- 状态: 有结果
- 来源: [Round 19](../../../experiments/revision/exp1_basic/rounds.md)

训练 25 / 50 / 75 / 100%：baseline 0.273 / 0.390 / 0.465 / 0.472，band + fit 0.443 / 0.528 / 0.564 / 0.585，每档 10/0/0。fusion 任何比例都不显著。

## E05 几何形状对照：box-mask
- 状态: 有结果
- 来源: [Round 18](../../../experiments/revision/exp1_basic/rounds.md)

band + fit 比 box-mask + 同一 fit 高 +0.086，比 box-mask 最好的后处理高 +0.044，都 10/0/0。

## E06 其他形状对照（椭圆、平移带、只加辅助头）
- 状态: 未做
- 来源: [revision_map R1-1](../revision_map.md)

未做。面积对等的对照（等面积椭圆、平移的条带）最值得补。

## E07 通用注意力模块
- 状态: 有结果
- 来源: [实验 4](../../../experiments/revision/exp4_attention/README.md)

只比模块：SE / CBAM / Non-local / CA 比 baseline +0.031 到 +0.058；band fusion 对 SE、CBAM、CA 打平，对 Non-local −0.034。band + fit 比四个模块高 +0.055 到 +0.081（模块加框修正后 +0.049 到 +0.059）。

## E08 完整检测器对比
- 状态: 进行中
- 来源: [detectors §0.7](../../../experiments/revision/exp3_comparison/detectors/README.md)

都不预训练、只翻转：band + fit 0.585 对 YOLOv8s 0.452。预训练：YOLOv8s 0.599、Faster R-CNN 0.724，都高于本文。缺 GPR 专用方法、参数量 / FLOPs 表。

## E09 band 监督插进 YOLOv8s
- 状态: 进行中
- 来源: [yolo_band](../../../experiments/revision/exp3_comparison/yolo_band/README.md)

COCO 预训练 + 全增广：0.697 → 0.711（n.s.）。从零、只翻转：+0.034（8/2），缺 box-mask 对照。

## E10 标注参数敏感性
- 状态: 有结果
- 来源: [实验 2](../../../experiments/revision/exp2_annotation_sensitivity/README.md)

厚度 ×0.5–×1.25、统一厚度：0.578–0.583（标准 0.585，n.s.）。跨度 ±25%：0.537（−0.047，最敏感）。15 个扰动档全部赢 baseline。

## E11 困难样本分层
- 状态: 进行中
- 来源: [Round 18](../../../experiments/revision/exp1_basic/rounds.md)

recall，baseline → band + fit：单翼（50）+0.142，8/0/2；畸变（39）+0.079，6/2/2；weak（29）+0.069 [−0.007, +0.152]，不显著；grouped（93）+0.011，不显著。CNR、杂波分层未做。

## E12 失败案例图、随机抽样示例
- 状态: 未做
- 来源: [vis_errors.py](../../../experiments/revision/exp1_basic/vis_errors.py)

工具有了，图还没挑。

## E13 标注时间与同预算比较
- 状态: 未做
- 来源: [Round 19](../../../experiments/revision/exp1_basic/rounds.md)

计时未做（现有 timelog 是复核旧初值的过程，不能用）。同预算可借 Round 19 的嵌套训练子集估算：band + fit 用一半数据 0.528，高于普通 baseline 全部数据 0.472，即对它 HBAT 耗时 ≤ 矩形框 2 倍仍占优；对最好的框监督后处理（全部数据 0.541，75% 时 0.504）门槛约 1.5 倍。注意这些实验的“矩形框”是 HBAT 派生框，不是另外手画的。不做第二位标注员（2026-11-29 定）。

## E14 同一标注员重复标注误差
- 状态: 有结果
- 来源: [revision_map R1-4](../revision_map.md)

顶点误差中位数：数据集 1 为 5.3 px（640 图），数据集 2 为 2.6 px（224 图）。

## E15 配对差异、置信区间、显著性
- 状态: 进行中
- 来源: [aggregate_cv.py](../../../experiments/revision/exp1_basic/aggregate_cv.py)

数据集 2 的配对 Δ、bootstrap 95% CI、Wilcoxon 已由脚本生成。跨数据集表还没有。

## E16 数据集 1 复现
- 状态: 进行中
- 来源: [dataset1](../../../experiments/revision/exp1_basic/dataset1/README.md)

pipe：0.375 → 0.441（+0.066，10/0/0）；rebar：−0.078；全部 +0.012（n.s.）。稳健性 config s224d4gb 上 pipe 未复现，原因未查。

## E17 跨数据集迁移：零样本 + 少样本
- 状态: 未做
- 来源: [revision_map R2-7](../revision_map.md)

未开始。投稿版 Table V 的两行还写反了（revision_map S1）。

## E18 λ 敏感性（新协议）
- 状态: 进行中
- 来源: [rounds.md](../../../experiments/revision/exp1_basic/rounds.md)

数据集 2 诊断过 λ，不改变 fusion 的结论；可替换 Fig. 6 的正式图表还没有。投稿版数据可直接算基线中位数。

## E19 截断双曲线的参数估计
- 状态: 进行中
- 来源: [yolo_band Round 3](../../../experiments/revision/exp3_comparison/yolo_band/README.md)

YOLO 预测 band 上做 fit：slope 误差 ×1.09（用框推 ×1.24）。本文轻量模型上的同样数字没算。

## E20 让网络沿 band 取样读特征（exp6）
- 状态: 进行中
- 来源: [实验 6](../../../experiments/revision/exp6_band_read/README.md)

3 seeds：给真实形状的上限 F1 +0.22；预测取样点 0.503 对 baseline 0.461，但和对照组持平。下一步密集监督，未试。

## E21 以曲线为单位的检测器（exp0）
- 状态: 进行中
- 来源: [实验 0](../../../experiments/revision/exp0/README.md)

curve_local 比框检测器 baseline +0.053（9/1），但不高于只用框标注的最好 pipeline。第 2 轮计划中。

## E22 信号编辑 benchmark 与反事实训练（exp5）
- 状态: 进行中
- 来源: [实验 5](../../../experiments/revision/exp5_signal_edit/README.md)

band attention 每图误检比 baseline 少（0.99 → 0.73，5 seeds）；回波变弱时 recall 曲线没有变平。反事实训练在编辑图上大幅提升，不迁移到真实 weak。

## E23 attention 与真实 band 的对齐
- 状态: 有结果
- 来源: [实验 4](../../../experiments/revision/exp4_attention/README.md)

像素 IoU：band 监督 0.38，不监督 0.04。不监督的图走同一 fit 只有 0.466（band + fit 0.585）。

## E24 半自动标注：计算机生成候选，人工校正选择
- 状态: 未做
- 来源: [hbat.py](../../../tools/annotation/hbat.py)

思路：程序给出候选双曲线，人只选和微调，用来缩短单目标耗时。要报：手动对半自动的耗时（同一人，图像分两半、交叉顺序）、人工改动量、两种标注训练出的结果是否一致。

## E25 与数据集官方标注的一致性
- 状态: 有结果
- 来源: [common.py](../../../experiments/revision/shared/common.py)

数据集 2：官方 169 框，HBAT 222 条（6 条无法参数化）；每个官方框都标到，没有框外新增；129 框对 1 条、40 框含多条。一对一的框 IoU 中位数 0.78（< 0.5 的 10/129）；数据集 1：官方 594 框，HBAT 600 条；按位置一对一核对，只有 5 张图条数少于框数（hyperbola46/48/61/65、line2888_0-6）；IoU 中位数 0.53。（之前按 gt_box_id 算出的“14 框没标、5 条无官方框”是错的。）限定：标注时能看到官方框，不算独立标注；现有主实验的训练和评估用的是 HBAT 派生框（222 个目标），不是官方框。

重复标注对照（2026-11-29，同一原图的 aug_1 与 aug_6，63 张）：官方框之间 IoU 中位数 0.755（< 0.5 的 6%，框数 85 / 83）；旧版 HBAT 派生框之间 0.721（< 0.5 的 15%，框数 68 / 86）。**现有数据不能说 HBAT 比官方框更一致**；旧版标注用的是旧工具和旧的取舍规则，现行规则下需要重测。

## E26 按官方框评估（结论是否依赖标框方式）
- 状态: 有结果
- 来源: [cv_summary.md](../../../experiments/revision/exp1_basic/runs_cv/cv_summary.md)

数据集 2，同一批预测（训练仍用 HBAT 派生框），改用官方框评估：baseline 0.331 → band + fit 0.500，+0.169 [+0.144, +0.191]，10/0/0。对 box-mask + fit 0.464：+0.035 [+0.003, +0.066]，8/0/2；对 box-mask + Voronoi + NMS 0.422：+0.078。fusion 对 baseline +0.022（8/0/2）。绝对值整体下降。

## E27 现行规则下的同人重复标注
- 状态: 未做
- 来源: [hbat.py](../../../tools/annotation/hbat.py)

隔几天把约 30 张图重新标一遍（不看第一次结果），报目标对应率、框 IoU、顶点和参数差。一个人就能做。
