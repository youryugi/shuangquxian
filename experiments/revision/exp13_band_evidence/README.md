# 实验 13：让注意力落到 band 上（不用 Non-local）

**问题**：band attention 的初衷是让网络靠双曲线本身、而不是靠背景做判断（用户，2026-11-30）。实验 9 的 band 配 Non-local 提了分，但实验 10 显示它更多用了 band 以外的信息。能不能不用 Non-local，让判断真正落到 band 上，同时不掉分？

方法主体不变（band 标注、band 监督的注意力头、concat 融合、同一个检测器），在上面加：

| 做法 | 怎么落到 band 上 | 推理时 |
|---|---|---|
| ① `ev` 监督判断依据 | 训练时，每张图正样本格的热图 logit 之和对输入图求梯度，\|梯度\| 落在本图 band 掩码（扩 4 px）以外的比例作为损失，权重 0.5（"right for the right reasons"，Ross et al. 2017 的思路） | 与原方法完全相同，不多任何模块 |
| ② `lw` band 加权的局部注意力 | 融合后的 28×28 特征，每格在 9×9 格（72 px）窗口里按预测的 band 概率加权平均，1×1 卷积 + BN（γ 零初始化）残差加回；权重就是 band 图，没有自己学的注意力权重 | 多一个 0.07 M 参数的模块 |

对照（同一做法、只换一处）：

| arm | ① ev | ② lw |
|---|---|---|
| `band` | 原 band 融合 + ① | 原 band 融合 + ② |
| `boxmask` | 原 box-mask 融合 + ①（允许区域换成框） | 原 box-mask 融合 + ②（权重换成框图） |
| `plain` | 没有注意力头，只加 ① | 没有注意力头，权重恒为 1（普通局部平均，只多上下文） |

参照组用实验 12 在同一 v2 划分上的 run（无 attention、原 band / box-mask 融合、普通 Non-local、band 配 Non-local），同 seed 初始化和数据顺序，按 seed 配对。

设置：数据集 2 两套正样本（`c_` 框中心、`t_` 框反推顶点）、数据集 1 新标注（`d1_s224_`，框中心）；5 折 × 10 seeds，共 18 组 900 个 run；band / box-mask 组再走拟合定框和 Voronoi 定框（实验 1 同一网格，合并验证集选参）。在 v2 划分的工作副本 `~/split_v2_mirror` 里跑，IWAC1 seed 0–4、IWAC2 seed 5–9。

代码：[train_ev.py](train_ev.py)（训练）、[evidence.py](evidence.py)（判断依据）、[eval_ev.py](eval_ev.py)（汇总、定框）、[run_ev.sh](run_ev.sh) / [run_ev_iwac2.sh](run_ev_iwac2.sh)。

检查（2026-11-30）：
- `--method ev --lam-ev 0` 与实验 12 的 `c_off_band`（v2，f0 seed0）权重和测试预测逐位相同。
- 双重反向传播在确定性模式下能跑；① 每轮约慢 3 倍。
- `evidence.py` 的"依据落在自己 band 上的占比"在实验 1 的同一个 run 上与实验 10 的结果相同（0.533497，47 个目标）。

## 指标

- 网络直接输出的 F1、AP50（合并验证集选阈值，IoU 0.5）；
- **依据落在自己 band 上的占比**（`own_band`，实验 10 的定义：每个目标的正样本格 logit 对输入图的 \|梯度\| 落在它自己 band 上的比例；band 区域厚度 × 1.25、下方延伸 1 倍厚度；只算数据集 2）；
- 本图正样本 \|梯度\| 落在 band 掩码以外的比例（`union_out`，① 训练时压的量）。

## 判断规则（开跑前定，2026-11-30）

按 seed 配对、95% CI，以 10 seeds 为准，每套正样本 / 数据集分别判断：

- **① 成立**，要 `ev_band` 对 `off_band`（同结构不加约束）同时满足：
  - `own_band` 更高（CI 不含 0）——注意力确实落到了 band 上；
  - 网络直接输出的 F1 没有显著下降（ΔF1 的 CI 上界 ≥ 0）。
  F1 显著上升另行说明。`ev_band` 对 `ev_boxmask` 的 `own_band` 和 F1 差如实报告（band 形状是否必要）。
- **② 成立**，要 `lw_band` 对 `off_band` 的网络直接输出 F1 更高（CI 不含 0）；对 `lw_plain`（只多上下文）、`lw_boxmask`、普通 Non-local、band 配 Non-local 的差，以及 `own_band`，如实报告。
- 拟合定框之后的数另列，对比实验 12 的 `off_band_fitbox`（v2 上的主方法）。
- 数据集 1 按 pipe / rebar / 全部报告，结论看 pipe。
