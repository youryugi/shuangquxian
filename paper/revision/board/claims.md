# 说法卡：投稿版里要守住什么

目标在这里，实验是手段。行号指投稿版 [2main.tex](../../manuscript/2main.tex)。

- 类型：**力保**（尽量保住原说法）/ **让步**（审稿人点名，退一步更稳）/ **跟着改**（方法或协议变了，描述要同步）。类型由你定。
- 现状：撑住 / 部分 / 还没。是**当前快照**（2026-11-29），不是结论，有新结果就改。
- “退路”只在所有路线都走不通时才用。

## C01 HBAT 是有用的标注工具
- 类型: 力保
- 现状: 部分
- 位置: §I 贡献 1、§III-A
- 意见: R1-4, R2-4
- 证据: E10, E13, E14, E24, E25, E26, E27

> A hyperbola-band annotation tool (HBAT) is developed for labeling hyperbola-band targets in GPR images.

- 要撑住: 与数据集官方标注一致、参数偏一点结果不垮、半自动后成本可接受。
- 手上有: 厚度和实测误差范围内结果稳定；同一人重复误差小；数据集 2 的目标与官方一一覆盖。
- 还要做: 半自动候选功能、计时、同预算估算；核对官方框评估。
- 退路: 只报敏感性和一致性，标注成本写进局限。
- 顺手改: 贡献里写 four parameters，§III-A 写 five adjustable parameters，要统一。

## C02 显式几何监督的 attention 提升检测
- 类型: 力保
- 现状: 部分
- 位置: 题目、摘要、§I 贡献 2
- 意见: R1-1
- 证据: E02, E03, E05, E06, E20, E21, E22, E26

> An explicit attention supervision mechanism based on geometric priors is proposed.

- 要撑住: 比不加 band 的同一检测器好，并能说明是双曲线形状在起作用。
- 手上有: band + fit（把 band 用于定框）两点都满足。只看网络输出（fusion）提升很小，也分不出形状。
- 还要做: 路线 A，把 fit 写成方法的一部分（现在就能写）。路线 B，让网络自身用上 band（exp6 密集监督还没试；exp0、exp5 是另两条）。
- 退路: 表述为“带监督学到的 band 用于定框”。

## C03 有限数据下、各训练比例都提升
- 类型: 力保
- 现状: 部分
- 位置: 摘要、§IV-B、Table II、结论
- 意见: R2-5, R2-6, R2-8
- 证据: E02, E04, E15

> the proposed method consistently improves the F1-score ... across training-data ratios, from 0.68 to 0.84 at best.

- 要撑住: 固定测试集、无同源泄漏时，每个比例都提升。
- 手上有: band + fit 每个比例都赢，数据越少提升越大。fusion 单独不行。
- 还要做: 取决于 C02 走哪条路线；走 B 则要重跑这张表。
- 退路: 无需退。但 0.68 → 0.84 这组数字不能沿用（旧划分有同源泄漏），换成新协议的数字。

## C04 优于通用注意力模块
- 类型: 力保
- 现状: 部分
- 位置: 摘要、§IV-D、Table III、结论
- 意见: R1-3, R2-3
- 证据: E07

> It also outperforms four representative data-driven attention modules, with fewer false detections and missed targets.

- 要撑住: 同一协议下赢 SE / CBAM / Non-local / CA。
- 手上有: band + fit 赢全部四个。只比模块本身打平或输。
- 还要做: 路线 B 有新方法时重比；“更少误检和漏检”按新结果的 P / R 核对。
- 退路: “通用模块给不出可用于定框的 band”。

## C05 结果更稳定
- 类型: 力保
- 现状: 还没
- 位置: §IV-B、§V-A、结论
- 意见: R2-8
- 证据: E04, E15

> the standard deviation decreasing from 0.20 to 0.03

- 要撑住: 多数设置下 seed 间波动明显变小。
- 手上有: band + fit 对 baseline 的 std 在 100% 是 0.019 对 0.030，75% 略小，25%、50% 反而略大。
- 还要做: 改看“每个 seed 都赢”（配对 10/0/0）是否足以表达可靠性。
- 退路: 把“更稳定”换成“提升在各 seed 上一致”。

## C06 换一个数据集也有效
- 类型: 力保
- 现状: 部分
- 位置: 摘要、§IV-F、Table IV
- 意见: R2-7, R2-8
- 证据: E16, E15

> Similar improvements are also observed on a second dataset with different GPR scenes.

- 要撑住: 另一数据集上各自重训练后也提升。
- 手上有: 管线类在主 config 上复现；另一 config 未复现；钢筋排下降。
- 还要做: 查 s224d4gb 为什么没复现。
- 退路: “在两翼可见的管线类目标上复现”。

## C08 弱、不完整、畸变目标少漏检
- 类型: 力保
- 现状: 部分
- 位置: §IV-C、结论
- 意见: R2-10, R2-1, R2-2
- 证据: E11, E22

> so weak or distorted targets are less likely to be missed.

- 要撑住: 三类困难目标的 recall 都提升。
- 手上有: 单翼明显，畸变勉强，weak 不显著（只有 29 个）。
- 还要做: weak 是主要缺口（信号编辑造弱目标是一条路，目前不迁移到真实 weak）。
- 退路: 只说 incomplete 和 distorted。

## C09 attention 对准双曲线结构
- 类型: 力保
- 现状: 部分
- 位置: §IV-C、Fig. 4、Fig. 5
- 意见: R2-2
- 证据: E23, E12

> In all scenes, the strongest responses lie on the reflection bands of the visible hyperbolas

- 要撑住: 有定量对齐指标，示例不是人工挑的。
- 手上有: 监督后与真实 band 的 IoU 0.38，不监督只有 0.04。
- 还要做: 随机抽样图和失败案例。
- 退路: 不需要。

## C07 增益与数据集特性无关
- 类型: 让步
- 现状: 还没
- 位置: §I 贡献 3
- 意见: R2-7
- 证据: E16, E17

> indicating that the benefit comes from the geometric prior rather than from dataset-specific characteristics.

R2-7 明确要求弱化。改为“各数据集重训练有收益，跨域迁移另说”，几何先验的论证交给 C02。

## C10 数据筛选与随机划分
- 类型: 跟着改
- 位置: §IV-A、§IV-F
- 意见: R2-1, R2-5, R2-6
- 证据: E01

> We manually screened the hyperbola samples, removing those that did not represent pipeline targets or lacked clearly visible wing features on both sides.

全部数据、分组划分、固定测试集。

## C11 网络结构与推理流程
- 类型: 跟着改
- 位置: §III-B、Fig. 3、Table I
- 意见: R1-1, R2-3
- 证据: E02

> The detection head follows a YOLO-style dense prediction paradigm

随 C02 的路线定稿（检测头、输入尺寸、是否有 fit）。

## C12 对 λ 不敏感
- 类型: 跟着改
- 现状: 部分
- 位置: §IV-E、Fig. 6
- 意见: R2-9
- 证据: E18

> the median F1 obtained with the attention constraint consistently remains between 0.78 and 0.84, substantially higher than the baseline value of 0.68.

统一用中位数或均值；新协议下重画。

## C13 与现有几何感知方法的区别
- 类型: 跟着改
- 位置: §II-B
- 意见: R2-3
- 证据:

> existing methods mainly incorporate them through inputs or network architectures

展开成对比表。若方法含 fit，不能说推理无额外开销。

## C14 跨数据集零样本迁移
- 类型: 跟着改
- 位置: §V-B、Table V
- 意见: R2-7
- 证据: E17

> cross-dataset performance collapses sharply in both directions

结论可保留，表的两行写反了，需重做。
