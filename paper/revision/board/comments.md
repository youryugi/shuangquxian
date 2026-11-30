# 意见卡：审稿人要什么

原文摘自 [reviewer_comments.txt](../reviewer_comments.txt)。逐条的长分析在 [revision_map.md](../revision_map.md)。“改稿: 不需要”表示只在回复信里处理。

## EIC 两个文件 + 加强 Discussion
- 打法: 写作
- 证据:

> For revision, two files should be submitted ... A "Discussion Section" is suggested for publications in JSTARS. Please improve the manuscript from this aspect.

最低要交：高亮版修改稿、逐条回复信；扩充 Discussion。

## AE 五个关键问题
- 打法: 写作
- 证据:
- 改稿: 不需要

> Key issues include: the sample selection excludes weak, incomplete, and distorted hyperbolas ...; the independent contribution of geometric priors versus added pixel-level supervision is not isolated; comparison with representative GPR detection methods is insufficient; annotation consistency, sensitivity, and transferability need clarification; and statistical reporting requires improvement.

最低要交：回复信开头写 Summary of major revisions，五点分别指向 R1 / R2 各条。

## R1-1 增益来自几何先验还是像素级监督
- 打法: 做实验
- 证据: E03, E05, E06

> Since the hyperbolic strip region serves as an auxiliary supervision mechanism, conduct validation experiments based on core hypotheses to determine whether the ultimate performance improvement stems primarily from the hyperbolic geometric priors themselves or from the added pixel-level supervision task, thereby demonstrating the independent contribution of the geometric supervision mechanism.

最低要交：掩码形状对照实验。

## R1-2 条带参数在复杂真实条件下的适应性
- 打法: 做实验 + 承认局限
- 证据: E10, E11, E16

> The hyperbolic supervision regions are generated parametrically as strip-shaped regions of fixed width. Assess the adaptability of these parameters under varying conditions in real-world radar scenarios—such as differences in frequency, background media, and target media—and when reflection characteristics vary. Specifically, evaluate their applicability when reflection curves are incomplete, overlapping, distorted, or subject to noise interference due to factors like heterogeneous backgrounds, terrain undulations, or complex targets. Determine whether the geometric priors employed possess adaptation mechanisms suitable for such complex real-world scenarios.

最低要交：分层评估 + 厚度敏感性；频率、介质无元数据，写进局限。

## R1-3 与代表性 GPR 检测方法比较
- 打法: 做实验
- 证据: E07, E08, E09

> The paper compares different attention modules; it is recommended to include a comparison with representative GPR target detection methods.

最低要交：完整检测器和 GPR 方法对比表。

## R1-4 一致性、参数敏感性、复杂双曲线
- 打法: 做实验 + 解释
- 证据: E10, E14, E19, E25, E26, E27

> As HBAT is one of the contributions of this paper, it is recommended to strengthen the explanation and analysis regarding how consistency in annotated data is ensured under different annotation schemes, the sensitivity analysis of how changes in annotation parameters affect the final detection performance, and whether parameters can be reasonably calculated for complex hyperbolas.

最低要交：三问分别回答。一致性口径：目标按数据集官方标注，不增不减；同框多条时逐条标。要同时说明训练和评估用哪套框。

## R2-1 筛选排除了弱、不完整、畸变样本
- 打法: 做实验
- 证据: E01, E11

> Section IV-A excludes samples without clearly visible wings on both sides, while Section IV-F selects intact pipeline reflections. This selection removes cases central to the stated motivation. Please evaluate a representative set of weak, incomplete, and distorted hyperbolas.

最低要交：用全部数据，按难度标签报告。

## R2-2 按可见度和杂波分层，给失败案例
- 打法: 做实验
- 证据: E11, E12

> Many hyperbolas in Figs. 4–5 remain visually discernible despite surrounding interference. Please quantify performance across different visibility and clutter levels, and include failure cases rather than relying on manually selected successful examples.

最低要交：分层表 + 失败案例图。

## R2-3 与几何感知方法的区别、完整检测器对比
- 打法: 解释 + 做实验
- 证据: E07, E08

> The advance over existing geometry-aware methods remains insufficiently established. Please clarify the distinction from GPR-Former and geometric-attention approaches discussed in Section II, and compare against suitable complete detectors rather than only substituted attention modules.

最低要交：§II 对比表；实验同 R1-3。

## R2-4 标注时间、一致性、同预算比较
- 打法: 部分接受：耗时、敏感性做；不做第二标注员
- 证据: E10, E13, E14, E24, E25, E27

> HBAT requires manual adjustment of several parameters. Please report annotation time, inter-annotator agreement, and sensitivity to band thickness and span. Comparisons at equal annotation-time budgets would better support the claimed value under limited labeling resources.

最低要交：手动 / 半自动耗时；厚度、跨度敏感性（已有）；同预算估算。标注者间一致性不做：用与官方标注的一致性、同一人重复误差代替，并写明局限。

## R2-5 图像来源与评估独立性
- 打法: 解释 + 换划分
- 证据: E01

> Random image splitting may not ensure independent evaluation if images originate from related survey lines or overlapping crops. Please document image provenance and separate related observations by survey, site, or original radargram where applicable.

最低要交：写清来源和分组方式。

## R2-6 固定测试集 + 递增训练集
- 打法: 做实验
- 证据: E04

> The training-ratio experiments also change the test-set size and composition. Please use a fixed independent test set and progressively increase the training subset to assess data efficiency more clearly.

最低要交：替换 Table II。

## R2-7 区分重训练收益与可迁移性能
- 打法: 让步 + 做实验
- 证据: E16, E17

> Table V already demonstrates poor cross-dataset transfer, with the proposed method providing no improvement over the baseline. Please distinguish benefits obtained after retraining from transferable performance, and moderate the claim that the gains are independent of dataset characteristics.

最低要交：重做迁移实验；收回过强表述。

## R2-8 配对差异与置信区间
- 打法: 补统计
- 证据: E15

> Reporting ten random seeds is valuable, but paired performance differences and confidence intervals would better establish the reliability of the gains. Please also report uncertainty for Table IV and qualify stability claims where Table II shows little improvement or increased variability.

最低要交：所有主表加配对 Δ 和 CI。

## R2-9 中位数与均值混用
- 打法: 接受小修
- 证据: E18

> Section IV-E compares positive-λ medians with the baseline value of 0.68, which Table II reports as a mean. Please reconcile these summaries and use consistent statistics when interpreting Fig. 6.

最低要交：统一统计量。

## R2-10 弱 / 不完整反射缺少证据
- 打法: 做实验 + 限定措辞
- 证据: E11

> The selection of clearly identifiable hyperbolas weakens the evidence supporting detection of weak or incomplete reflections.

最低要交：只保留有证据的说法。
