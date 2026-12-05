# 大修阶段实验（2026-11 起）

计划来源：[paper/revision/revision_map.md](../../paper/revision/revision_map.md)（审稿意见逐条分析 → 第 3 步实验表）。本页只做导航和状态，数字和分析在各实验自己的 README 里。

## 0. 主方法 band + fit：定义和全部结果（2026-11-24 汇总）

本节把主方法在各实验里的结果放在一处，每个数字都链接到它的原始记录。fusion 单独（`hbatbox_flipfix_abs`，0.496）**不是**主方法的结果。

**定义**：
- 训练：attention head 用 HBAT band mask 监督（λ = 0.7，concat fusion，原 conv head），实验名 `hbatbox_flipfix_abs`。
- 推理：沿预测的 band 给每个检测拟合一条双曲线（顶点 + slope），检测框扩到盖住 band 支持的那段曲线（[fit_hyperbola.py](exp1_basic/fit_hyperbola.py)、[infer_bandbox.py](exp1_basic/infer_bandbox.py)）。
- 后处理参数在 10 seeds 的合并验证集上全局选一次，测试集不参与：band 阈值 0.7、种子分数 0.1、union、NMS 0.5（`exp1_basic/runs_cv/bandbox/chosen.json`，验证 0.587 / 测试 0.585）。
- 结果目录：`exp1_basic/runs_cv/ds2/hbatbox_flipfix_abs_fitbox/`（5 折 × 10 seeds = 50 个）。

**对照**：
- baseline `hbatbox_flipfix_none`。
- box-mask control（监督换成填实的 HBAT 框，其余不变）：走同一个 fit 是 `hbatbox_flipfix_boxmask_fitbox`；box-mask 最好的后处理是 Voronoi + NMS，`hbatbox_flipfix_boxmask_bandbox_nms`。
- scale control `hbatbox_flipfix_none_scale`。
- 上限：真实 band + fit `hbatbox_flipfix_abs_gtfitbox`。

**全部结果**（F1@IoU0.5，5 折合并 × 10 seeds，按 seed 配对；Δ = 配对均值 [95% CI]，胜/平/负）

| 实验 | 设置 | band + fit | 对 baseline（不加 attention） | 对 box-mask 对照 / 其他方法 | 原始记录 |
|---|---|---|---|---|---|
| **实验 1 Round 18（正式结果）** | 数据集 2，全部训练数据 | **0.585 ± 0.019** | 0.472 → 0.585：**+0.112 [+0.093, +0.132]，10/0/0**；AP50 +0.170 | box-mask + 同一 fit（0.499）+0.086 [+0.068, +0.105]；box-mask 最好的后处理（0.541）+0.044 [+0.026, +0.062]；scale control +0.093；三项都是 10/0/0。真实 band + fit 上限 0.662 | [rounds.md Round 18](exp1_basic/rounds.md#round-18修好翻转后重跑band--hyperbola-fit-的正式结论)、`exp1_basic/runs_cv/cv_summary.md` |
| 实验 1 Round 19（数据效率，替换 Table II） | 数据集 2，固定测试集，训练 25 / 50 / 75 / 100% | 0.443 / 0.528 / 0.564 / 0.585 | +0.170 / +0.138 / +0.098 / +0.112，全部 10/0/0 | 各比例 box-mask 最好的后处理：+0.046 / +0.055 / +0.055 / +0.044 | [rounds.md Round 19](exp1_basic/rounds.md#round-19固定测试集--递增训练数据数据效率回应-r2-6)、`exp1_basic/runs_cv/data_efficiency/summary.md` |
| 实验 1 数据集 1 第 2 轮 | s224（主 config），**pipe** | 0.441 | 0.375 → 0.441：+0.066 [+0.037, +0.098]，10/0/0 | box-mask + 同一 fit +0.058、Voronoi + NMS +0.049，都 10/0/0 | [dataset1/README](exp1_basic/dataset1/README.md)、`exp1_basic/dataset1/results/r2_fit.md` |
| 〃 | s224，rebar / 全部类别 | 0.046 / 0.297 | rebar −0.078（0/0/10）；全部 +0.012 [−0.006, +0.031]（n.s.） | 全部类别：box-mask + fit +0.033（9/0/1） | 〃 |
| 〃 | s224d4gb（稳健性 config），pipe / 全部类别 | 0.323 / 0.254 | pipe −0.005（n.s.）；全部 −0.029（1/0/9） | pipe 对 box-mask + fit −0.014（n.s.）：**未复现** | 〃 |
| 实验 2（标注敏感性） | 数据集 2，15 套扰动的 band 标注重新训练 | 0.521–0.583（标准 0.585） | 15 档全部赢，最差 +0.049，10/0 | 厚度 ×0.5–×1.25、统一厚度、实测误差（顶点 2 px、slope ±10%、重复标注）下对 box-mask 最好的后处理仍 +0.031 到 +0.042；跨度 ±25%、厚度 ×0.25 / ×1.5 / ×2、误差翻倍时对 box-mask 不再显著 | [实验 2 README](exp2_annotation_sensitivity/README.md) |
| 实验 3（检测器对比） | 数据集 2，不预训练、只翻转 | 0.585 | — | 对从零 YOLOv8s（0.452）+0.133 [+0.116, +0.150]，AP50 +0.132（两组 seed 无配对，独立 bootstrap）；低于预训练 YOLOv8s（0.599）和 Faster R-CNN（0.724）。YOLO 那几行没有走 fit | [detectors README §0.7](exp3_comparison/detectors/README.md#07-结果2026-11-22)、`exp3_comparison/detectors/cv_compare.md` |
| 实验 3（YOLO + band） | COCO 预训练、全套增广的 YOLOv8s 上走 fit | 0.681 | YOLO baseline 0.697，band arm 0.711；fit 让 band arm 掉 −0.029（1/0/9） | 对 box-mask + fit +0.070（10/0/0）。强检测器上 fit 不提 F1，只在被图像边缘截断的双曲线上给出更准的 slope（误差 ×1.09，用框推是 ×1.24） | [yolo_band README](exp3_comparison/yolo_band/README.md) |
| 实验 4（通用注意力模块） | 数据集 2，对 SE / CBAM / Non-local / CA | 0.585 | — | 对四个模块 +0.055 到 +0.081（9/1 到 10/0）；模块也加 scale control 后 +0.049 到 +0.059（10/0）；不监督的 attention 走同一 fit 只有 0.466（−0.119，10/0） | [实验 4 README](exp4_attention/README.md) |

**不要当主方法结果引用**：
- `hbatbox_aug_*_fitbox`（Round 15、16 的 0.530 / 0.549）：带翻转 bug，以 `hbatbox_flipfix_*` 为准。
- U-shaped decoder 版（`hbatbox_flipfix_abs_unet_fitbox`）：同样是 0.585，和原 head 打平，主方法用原 head。
- Round 22 "解释掉再拟合"（0.594 / 0.597，8/10）：在全部规则里统一按验证集选时选不中，只能作附加分析。

**主方法还没覆盖的地方**：
- 数据集 1 的 rebar：fit 把成排的团状目标拟成一条，结果被拉低。
- s224d4gb 上 pipe 没有复现，原因未查。
- weak / grouped 目标上不如 CBAM / Non-local（实验 4），grouped 对 baseline +0.011，不显著。
- 从零 YOLOv8s 没有走 fit 的对应行。

## 1. 目录（2026-11-22 按实验整理）

| 目录 | 实验 | 作用 | 文档 | 状态 |
|---|---|---|---|---|
| `exp1_basic/` | **实验 1：基础实验** | 本文轻量 CenterNet 上有无 band attention（严格协议）→ band 用来定框（band + hyperbola fit）→ 和 box-mask 对照比、数据效率、grouped targets | [README](exp1_basic/README.md)（答案、总览、下一步、文件位置）+ [rounds.md](exp1_basic/rounds.md)（逐轮记录） | **数据集 2 完成**；数据集 1 第 2 轮完成：pipe 复现（band + fit +0.066，10/10），rebar 被 fit 拉低（[exp1_basic/dataset1/](exp1_basic/dataset1/README.md)） |
| `exp2_annotation_sensitivity/` | **实验 2：标注敏感性** | 扰动 HBAT 参数（厚度、跨度、顶点、slope、重复标注误差）重画监督掩码，看 band + fit 的提升还在不在（R1-4、R2-4、R1-2） | [README](exp2_annotation_sensitivity/README.md) | **数据集 2 完成**；两位标注员之间的一致性等第二位标注员 |
| `exp3_comparison/` | **实验 3：对比** | 和成熟检测器比：`detectors/` 是 YOLOv8s / Faster R-CNN 等的对比表和 band 插件代码（`band_yolo.py`）；`yolo_band/` 是 band 辅助监督插进 YOLOv8s 的实验（预训练、从零，box-mask 对照，不重训的诊断） | [detectors/README](exp3_comparison/detectors/README.md)、[yolo_band/README](exp3_comparison/yolo_band/README.md) | **数据集 2：和成熟模型的对比完成**（YOLOv8s 预训练 / 从零、Faster R-CNN 预训练） |
| `exp4_attention/` | **实验 4：注意力机制对比** | 投稿版 Table III 的四个通用注意力模块（SE、CBAM、Non-local、CA）在实验 1 的网络和协议下重做，加 attention 分支不监督的对照；和 band fusion、band + fit 配对比较 | [README](exp4_attention/README.md) | **数据集 2 完成** |
| `exp0/` | **实验 0：重新构思 band attention** | 以曲线为单位的检测器（顶点 + slope + 半宽）、沿曲线聚合层；漏检诊断、可分性探针、固定预算 recall | [README](exp0/README.md) | 第 1 轮 + 诊断完成（2026-11-26） |
| `exp5_signal_edit/` | **实验 5：信号编辑 benchmark** | 用 band 把回波和背景分开，按 α 衰减 / 抹掉，造标签精确的弱目标；在编辑后的测试图上比较各方法找回已标注目标的能力，以及目标被抹掉后靠上下文"脑补"的程度 | [README](exp5_signal_edit/README.md) | 进行中（2026-11-26） |
| `exp6_band_read/` | **实验 6：band 标注监督"该看哪里"** | 每个中心格预测取样点读特征，框仍由回归头给出；对照 = 不监督 / 框内网格 / 框反推伪弧 / band，另有真实形状上限 | [README](exp6_band_read/README.md) | 上限 F1 +0.22；预测取样点各组持平，诊断完成（2026-11-29） |
| `exp8_fusion_path/` | **实验 8：band 进入检测器的结构** | 融合挪到 bottleneck 前 / 融合后长条卷积 / attention 头加 Non-local，两套正样本，box-mask、不监督、真实 band 对照 | [README](exp8_fusion_path/README.md) | 完成（2026-11-29）：三个改动都没有稳固的 band 增益，瓶颈在 band 预测质量 |
| `exp9_band_guided_nl/` | **实验 9：band 引导的 Non-local 融合** | band 融合之后加 Non-local，band 图当注意力权重 / 直接监督注意力；两套正样本，普通 Non-local、box-mask、不监督对照，再接拟合定框；数据集 1 复现 | [README](exp9_band_guided_nl/README.md) | 完成（2026-11-30）：数据集 2 网络输出 0.472 → 0.542（10/0），加 fit 0.622（现主方法 0.585）；数据集 1 的 pipe 加 fit 0.439，与现主方法持平，网络输出不复现 |
| `exp10_background_probe/` | **实验 10：靠双曲线本身还是靠背景** | 只做推理：抹掉双曲线 / 换掉背景后重新检测，以及判断依据（梯度）落在 band 上的占比；实验 1、9 的模型 | [README](exp10_background_probe/README.md) | 完成（2026-11-30）：baseline 已有 56% 的依据在 band 上；原 band 融合小幅改善可分性；Non-local 各版本更多用 band 以外的信息 |
| `exp11_ds1_old_annotation/` | **实验 11：数据集 1 用旧标注重跑** | 原论文时期的 HBAT 标注（106 个原图、全部 pipe、162 个目标），同协议跑无 attention / band / box-mask / Non-local 各 arm + 定框 | [README](exp11_ds1_old_annotation/README.md) | 完成（2026-11-30）：现主方法 0.492 → 0.578（10/0）；band 配 Non-local + fit 0.598 |
| `exp12_split_v2/` | **实验 12：不泄露的划分（v2）上重跑核心结果** | 修掉部分重叠截图的泄露后，主方法、原融合、Non-local 各组在数据集 2 / 数据集 1 新旧标注上重跑（1400 个 run） | [README](exp12_split_v2/README.md) | 完成（2026-11-30）：绝对数下降，band + fit 仍成立 |
| `exp13_band_evidence/` | **实验 13：让判断依据落到 band 上** | ① 输入梯度约束（RRR / GradMask 类）② band 加权局部注意力 | [README](exp13_band_evidence/README.md) | 完成（2026-12-01）：都没过；① 依据挪到 band 上但 F1 −0.056 |
| `exp14_fit_layer/` | **实验 14：可微拟合层** | 把 fit 做成网络里的一层（straight-through + softmax 选曲线），拟合框的 GIoU 损失训练 band 和 wh 头；box-mask 对照；本机 v2 划分重训参照组 | [README](exp14_fit_layer/README.md) | 第一版预览（`c_`，5 seeds，2026-11-30）：对现主方法 −0.022 [−0.048, +0.004]，band IoU −0.068；诊断：训练用的中心格种子正是 fit 不起作用的情形，下一版待定 |
| `exp15_band_attention/` | **实验 15：找网络真正在用 band 注意力的方法（9 小时自主探索）** | 插件式训练脚本；12 个方法 × band / box-mask / unsup，推理时换均匀图的消融；独立核查 | [README](exp15_band_attention/README.md) | 完成（2026-12-01）：见 README 开头的总结 |
| `exp16_version_a/` | **实验 16：版本 A（读图器 + fit）预先登记复现** | 数据集 1 新标注 seed 0–9、数据集 2 / 数据集 1 旧标注新 seed 10–19；两条主比较 | [README](exp16_version_a/README.md) | 完成（2026-12-01）：对论文主方法三个设置都过；对 box-mask + fit 数据集 1 新、数据集 2 过，数据集 1 旧没过。消融：收益在读图器（不依赖监督方式），band 监督只通过 fit 起作用（band + fit 对不监督 + fit 三个设置都过）。补充：由框反推的伪 band + fit 拿到几乎全部收益（版本 A 上手工 band 对伪 band 都不显著）；只加上下文的对照（ctxf / ctxb）与读图器网络打平或更好——网络层面注意力图没有作用，收益在 fit；band 只作旁路输出 + fit（ctxbh）与版本 A 打平（点估计略高），对论文主方法和同结构 box-mask + fit 三个设置都显著 |
| `exp17_attention_box/` | **实验 17：框由注意力读出（还能不能叫 attention）** | abx（实例注意力读框，去掉 wh 回归头）/ abu（回归框 ∪ 注意力，只试跑）/ abv（加竞争）；seed 与实验 16 相同 | [README](exp17_attention_box/README.md) | 完成（2026-12-01）：网络内 band 对 box-mask 三轮都打平或不成立（框的范围相同，结构性）；abx 在数据集 2 好于回归头（+0.027）、数据集 1 不成立；abv 在数据集 1 上失败。另报：abx band + fit 0.489 / 0.618 / 0.594，与旁路版打平，对论文主方法、同结构 box-mask + fit、不监督 + fit 三个设置都显著——可以叫 attention 的候选，但要换新 seed 复现。第 4–5 轮（收益来自 band 注意力本身）：用图修正回归框（abm / abn）、读图器读交叉拟合的图（xfr）都没过验证集筛选；收益只在带双曲线先验的硬解码里出现。第 6 轮（12-02）：pbst 在 v2 划分上重跑、与 ctxb 配对，按规则三个设置都没通过（band − ctxb +0.002 / +0.013 / +0.034，band − box-mask +0.004 / +0.043 / +0.030）；另报 pbst band + fit 0.510 / 0.602 / 0.630，好于论文主方法 + fit，与旁路版 band + fit 分不开。 第 7 轮（12-02）：逐列定位注意力（cwa / cwg，借鉴车道线检测的逐行分类）没过验证集筛选（对同模型回归框 +0.003 / +0.039 / −0.018）；给真值图时读出很准，瓶颈是预测图质量。 第 8 轮（12-02）：clDice 连通性损失 / 条带池化注意力头（cld / stp / stc）提高了图的骨架精度，但 fit 之后的验证集 F1 不升反略降，没过筛选。 第 9 轮（12-02）：pbst 对无注意力 baseline 在新 seed 30–39 上复现（+0.092 / +0.089 / +0.139），但 band 对框掩码只在数据集 2 上复现（+0.025）。第 10 轮：翻转平均 / EMA / dropout 让 band 图 IoU 最多 +0.03，fit 之后没有稳定增益，没过筛选。 第 11 轮（12-03）：软目标（sft 距离目标 τ = 3 px / sfa 只去二值化）没过验证集筛选（fit 后 F1 对参照 sft +0.004 / −0.007 / 0.000，sfa −0.011 / −0.021 / −0.002）；sft 让骨架召回三个设置都涨（+0.012 / +0.035 / +0.027），但 fit 后 F1 没涨；起作用的是距离坡度而非亚格信息。 |
| `exp18_band_pretrain/` | **实验 18：只增强注意力监督（预训练门槛实验 + 辅助 batch）** | 门槛：只训 band，ds1 → ds2 验证集 band IoU；第 2 轮：辅助 batch（ds1 pipe / ds2 增强 / 两者）+ BN、box-mask 对照，数据集 2 v2 划分 | [README](exp18_band_pretrain/README.md) | 门槛实验（2026-12-01）：零样本 0.143（域内 0.342）；预训练后原样微调收益被洗掉（±0.002）；合并训练 +0.013。第 2 轮（2026-12-02，辅助 batch 只算注意力损失 + 增强，10 seeds）：+ fit 对主方法 +0.018 [+0.001, +0.034]（7/3），BN / box-mask / 无 attention 三个对照都过，测试 band IoU 0.363 → 0.389；第 3 轮（冻结 BN 滑动统计量）：ds1 单独做辅助 batch 不再有害，证实是 BatchNorm 的问题；"两者"臂 + fit +0.017 [+0.006, +0.029]。**第 4 轮（新 seed 20–29，定框参数固定）：+ fit 对主方法 +0.034 [+0.018, +0.049]（9/1），复现成立**；20 个 seed 合并 +0.026 [+0.014, +0.037]。网络直接输出不变，收益只在 fit 之后；增量是否 band 独有未定（合并后 band 收益 − box-mask 收益 +0.010，不显著） |
| `exp19_fpn_geometry/` | **实验 19：多尺度 Region Head（FPN）+ Geometry Head** | FPN（stride 2–32）出区域图 + 深监督；几何头逐格预测到顶点的偏移 / slope / 切线；投票解码（geofit）；`orig` / `ogeo` / `fpr` / `fpg` × band / box-mask，三个设置 10 seeds | [README](exp19_fpn_geometry/README.md) | 第 1 轮 2026-12-03 开跑 |
| `shared/` | 共用 | 数据导出（`prepare_data.py` → `datasets/`，不入库）、统一评估（`evaluate.py`）、`common.py` | [README](shared/README.md) | |

依赖关系：四个实验都读 `shared/datasets/`、调 `shared/evaluate.py`。实验 2 的训练和后处理借用实验 1 的管线（`run_seeds.py`、`infer_bandbox.py`、`aggregate_cv.py`），750 个 run 也放在 `exp1_basic/runs_cv/ds2/` 下以便和实验 1 的 baseline、box-mask 配对；实验 3 的 `yolo_band/` 用 `detectors/` 的训练脚本，聚合和分层分析借用实验 1 的 `aggregate_cv.py`、`diag_strata.py`、`fit_hyperbola.py`。实验 4 同实验 2：训练和后处理用实验 1 的 `train_basic.py --attn-block`、`run_seeds.py`、`infer_bandbox.py`，250 个 run 放在 `exp1_basic/runs_cv/ds2/hbatbox_flipfix_{se,cbam,nonlocal,coord,unsup}*`，模块代码在 `shared/attn_blocks.py`。

**划分泄露（2026-11-30 发现）**：两个数据集都有少量测试图与训练图部分重叠（同一测线的不同截取窗口；数据集 1 17 个、数据集 2 11 个测试原图），原分组没有抓到。去掉这些测试图后各方法 F1 下降 0.004–0.036，配对结论不变，见 [shared/leak_check.md](shared/leak_check.md) 和 [data/splits/README.md](../../data/splits/README.md) 末节。划分文件尚未修改。

所有 revision 实验的评估口径一致：预测框先裁到图内再匹配（2026-11-21 起）、IoU 0.5 greedy matching、validation set 选 threshold、test F1 为主指标、另报 AP50；正式结果一律 5-fold 合并 + 10 seeds 配对 + bootstrap CI + Wilcoxon。

## 2. 实验总表（对应 revision_map 第 3 步）

| 优先级 | 实验 | 回应 | 状态 | 结论 / 位置（Round 见 exp1_basic/rounds.md） |
|---|---|---|---|---|
| 1 | 主表重跑：有 / 无 attention，两个数据集 | R2-5、R2-6 | **数据集 2 完成**（Round 4 两次硬件复现；Round 18 修好翻转后的正式结果）；数据集 1 第 2 轮完成（[dataset1/](exp1_basic/dataset1/README.md)），fusion 两个 config 都无作用 | fusion +0.023（8/2），和换卡噪声同量级；**band + hyperbola fit 0.472 → 0.585（+0.112，10/10）** → Round 4、18 |
| 1 | 固定测试集 + 递增训练集（替换 Table II） | R2-6、R2-8 | **数据集 2 完成** | 训练数据 25 / 50 / 75 / 100%：band + fit 每个比例都赢 baseline（+0.170 / +0.138 / +0.098 / +0.112，10/10）和 box-mask 最好的后处理（+0.044 到 +0.055）；fusion 任何比例都不显著 → Round 19 |
| 1 | 几何先验消融：矩形框 / 椭圆 / 平移带 / 抛物线带 / 只加辅助头 | R1-1 | 矩形框（box-mask control）按正式协议完成；其余形状未做 | fusion 上 band 对 box-mask −0.008（n.s.）；按形状定框后 band 对 box-mask + fit **+0.086**、对 box-mask 最好的后处理 **+0.044**（都 10/10），同参数 145/180 → Round 13、18 |
| 1 | 困难子集、按可见度分层、失败案例 | R2-1、R2-2、R2-10 | 数据集 2 分层 recall 完成；CNR / 杂波未算；失败案例图有工具（`vis_errors.py`），未选图 | baseline → band + fit：单翼 +0.142（8/2）、畸变 +0.079（6/2/2）、weak +0.069（n.s.）；grouped 对 baseline +0.011（n.s.），对 box-mask +0.105 → Round 18 |
| 1 | 数据集 1 按类别报告（管线 / 钢筋排） | R2-1、R1-2 | 第 2 轮完成，按 pipe / rebar / 全部报告 | s224：band + fit 的 pipe 0.375 → 0.441（+0.066，10/10），比 box-mask + 同样后处理高 0.049–0.058（10/10）；rebar 0.124 → 0.046；全部 +0.012（不显著）；s224d4gb 上 pipe 未复现 → [dataset1/](exp1_basic/dataset1/README.md) 第 2 轮 |
| 1 | 完整检测器对比 + 插件实验 | R1-3、R2-3 | **数据集 2 完成**（实验 3）：YOLOv8s 预训练 / 从零、Faster R-CNN 预训练，5 折 × 10 seeds；从零 YOLOv8s 的 box-mask 对照、预训练只翻转 YOLOv8s + band 未跑 | 条件对齐（都不预训练、只翻转）时本文 + band 0.496 对 YOLOv8s 0.452，主方法 band + fit 0.585（+0.133，三个指标都更高，11-24 补进表）；band 在从零 YOLOv8s 上 +0.034（8/2），在预训练 YOLOv8s 上不显著；Faster R-CNN 预训练 0.724 最高 → [detectors/README](exp3_comparison/detectors/README.md) 0.7 节、[yolo_band/README](exp3_comparison/yolo_band/README.md) |
| 1 | 通用注意力模块对比（SE、CBAM、Non-local、CA，替换 Table III） | R1-3、R2-3、R1-1 | **数据集 2 完成**（实验 4） | 只比注意力模块：四个模块都赢 baseline（+0.031 到 +0.058），band fusion 对 SE / CBAM / CA 打平、对 Non-local −0.034（0/10）；同结构不监督对 band 监督 +0.006（n.s.）。**band + fit 赢全部四个模块**（+0.055 到 +0.081；模块加 scale control 后仍 +0.049 到 +0.059，10/10）；不监督的 attention 走 fit 只有 0.466 → [实验 4](exp4_attention/README.md) |
| 1 | 敏感性：thickness ×0.25–2、统一厚度、span ×0.75 / 1.25 | R1-4、R2-4、R1-2 | **数据集 2 完成**（实验 2） | 厚度 ×0.5–×1.25 和统一厚度不显著（0.578–0.583 对 0.585）；跨度 ±25% 掉 −0.047；全部档位赢 baseline → [实验 2](exp2_annotation_sensitivity/README.md) |
| 2 | 敏感性：顶点偏移、slope 扰动、重复标注误差 | R1-4 | **数据集 2 完成**（实验 2） | 实测误差水平（顶点 2 px、slope ±10%、同一人重复标注）下不显著，仍对 box-mask 最好的后处理 +0.03；误差翻倍后对 box-mask 不再显著 → [实验 2](exp2_annotation_sensitivity/README.md) |
| 2 | 跨数据集：零样本 + 少样本 | R2-7 | 未开始 | |
| 2 | box refinement 做进推理 + scale control + upper bound | R1-1 增益来源 | ds2 完成（Round 18 取代 Round 6、12 的数字） | band + fit 对 scale control +0.093（10/10）；真实 band + fit 上限 0.662 → Round 6、12、18 |
| 2 | 上限与结构诊断：oracle fusion、extent、stride 4、λ、gate、训练集 25–100% | 解释 R1-1 | ds2 完成 | 都不改变"fusion 只有 +0.02" → Round 7–10（训练集比例由 Round 19 取代） |
| 2 | stage 2 框回归（按每条双曲线，只用框标注）+ band / boxmask / oracle arm | 对照（11-21 决定不在主线上） | ds2 完成 | +0.159（10/10）；band 在 stage 2 上无额外作用。它不用 band，证明的是"再回归一次框有用"，不作为 band 方法要超过的对照 → Round 14 |
| 2 | **hyperbola fit** 代替 Voronoi split；**U-shaped decoder** attention head | grouped targets；band 质量 | ds2 完成 | fit 是 Round 18 主结论的后处理；预测 band 测试 IoU 只到 0.42（受数据量限制）→ Round 15、16、18 |
| 2 | 参数化检测头（网络直接输出双曲线参数） | band 标注的其他用法 | ds2 完成 | 参数化 +0.08，但只用框反推参数的 pseudo 拿到几乎全部；顺带发现翻转增强 bug → Round 17 |
| 2 | 形状外推、曲线归属、加权损失；fit 之后的配对规则 | grouped targets | ds2 完成（实验 1 Round 20、22） | Round 20 四种补法都没有提升；Round 22 只有"解释掉再拟合"对 band 有小幅提升（+0.010 / +0.012，8/10）→ [实验 1 README](exp1_basic/README.md) |
| 3 | 同等标注预算比较 | R2-4 | 未开始 | |

## 3. 当前结论与下一步

每个实验的结论只写在它自己 README 的开头："答案"和"下一步"：[实验 1](exp1_basic/README.md)（逐轮过程在 [rounds.md](exp1_basic/rounds.md)）、[实验 2](exp2_annotation_sensitivity/README.md)、实验 3（[detectors](exp3_comparison/detectors/README.md)、[yolo_band](exp3_comparison/yolo_band/README.md)）。上面第 2 节只放一句话结论和链接。

## 4. 新开一个实验时

1. 在本目录下建 `exp<N>_<name>/`（编号接着现有实验），README 按[根目录 README 的"写文档的约定"](../../README.md#写文档的约定)写：开头给答案，正文按 Round 时间线，每轮"为什么做 / 做了什么 / 结果 / 结论"，次要的大表放进 `<details>` 折叠，术语用英文并在开头放术语表。
2. 数据用 `shared/prepare_data.py` 导出，评估调 `shared/evaluate.py`，不要另写口径。
3. 多 seed 用 `exp1_basic/run_seeds.py` / `aggregate_cv.py` 的模式：每个 run 一个目录、`run_info.json` 记全部参数、已完成的自动跳过、按 seed 配对统计。推理步骤的参数在合并 validation set 上全局选。
4. 做完在本页第 2 节更新状态和结论位置。
