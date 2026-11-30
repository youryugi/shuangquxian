# 实验 9：band 引导的 Non-local 融合

**问题**：怎样让 band attention 在网络内部真正起作用（不靠拟合定框），同时不改方法的主体（band 标注、band 监督的 attention、同一个检测器）。

**想法**：现在的融合只是把 band 图当一个额外通道拼进特征，网络可以不理它。attention 的本义是"决定每个位置去哪里取信息"。Non-local 模块正好做这件事（每格可以从全图任何一格取特征），而且它是实验 4 里唯一稳定有效的通用模块（不监督 +0.058，10/0）。这里让 band 来决定它看哪里。

**答案（2026-11-30，5 折 × 10 seeds；1–6 是数据集 2，7 是数据集 1）**

1. **网络本身的提升变大了。** 论文原 baseline（框中心正样本）上，band 当注意力权重 0.472 → 0.542，+0.070 [+0.057, +0.084]（10/0），AP50 +0.054（10/0）；原融合只有 +0.023。比普通 Non-local（0.503）高 +0.039 [+0.018, +0.058]（8/2）。开跑前定的两条标准在原 baseline 上通过；在框反推顶点的 baseline 上只过第一条（对无 attention +0.025，7/3；对普通 Non-local +0.007，不显著）。
2. **加拟合定框后 0.622（原 baseline）/ 0.618（强 baseline）。** 比现主方法（原融合 + fit，0.585 / 0.579）高 +0.037（8/2）/ +0.039（10/0）；比无 attention 高 +0.150 / +0.057（都 10/0），实验 7 里强 baseline 上只有 +0.019（不显著）。比 box-mask 版最好的后处理高 +0.048（10/0）/ +0.019 [+0.000, +0.036]（8/2）。
3. **"当权重"这一步本身不显著，起作用的是"band attention + Non-local"这个组合。** 原 band 融合 + 普通 Non-local：网络输出 0.532（差 +0.010，不显著），加 fit 0.608 / 0.622（差 +0.014 / −0.004，不显著）。
4. **网络直接输出时 band 和 box-mask 打平**（0.542 对 0.552）；band 形状的优势仍在定框一步（band + fit 对 box-mask + fit +0.086 / +0.090，10/0；不监督的图 + fit 只有 0.497）。
5. **直接监督注意力（`aff`）无效**：测试图上注意力 67% 落在自己的 band 上，但 F1 只有 0.489 / 0.570。
6. 对实验 4 的四个通用模块：网络输出只显著赢 SE（+0.038），对 CBAM / Non-local / CA +0.012 到 +0.025（不显著）；加 fit 后全赢（+0.092 到 +0.118，9/1 到 10/0）。
7. **数据集 1（s224，10 seeds）只复现了一半。** pipe 上网络直接输出 0.375 → 0.390（+0.015 [−0.002, +0.033]，不显著，开跑前的第一条没过）；加 fit 0.439（+0.064 [+0.043, +0.086]，10/0，第二条过），和现主方法 0.441 持平，即 Non-local 在数据集 1 的 pipe 上没有额外作用。rebar 0.080（现主方法 0.046，+0.034，9/1；仍低于无 attention 的 0.124）；全部类别 0.306，对无 attention +0.020 [+0.003, +0.037]（8/2）。band + fit 对 box-mask + fit：pipe +0.053（10/0）。
8. **和"靠双曲线本身"的初衷方向不一致**（[实验 10](../exp10_background_probe/README.md)）：加 Non-local 的各版本，判断依据落在目标自己 band 上的占比从 0.56 降到 0.36–0.39。把 band 外的权重下限从 0.02 降到 0.001（`c_strict_*`）F1 保持（0.531），但占比没有回升（0.365）。

## 设计

检测器、band 监督的 attention 头、concat 融合都与实验 1 相同；在融合之后、检测头之前加一个 Non-local（28×28，不子采样）。代码 [train_nl.py](train_nl.py)。

| 方法 | 做法 | arm |
|---|---|---|
| `nl` | 普通 Non-local，看哪里完全自己学 | `none`（baseline + Non-local）、`band`（原 band 融合 + Non-local） |
| `bias` | band 图当注意力权重：每格取特征时，各位置的权重乘上预测的 band 概率 | `band`、`boxmask`、`unsup`（attention 头不监督） |
| `aff` | 直接监督注意力：框内或 band 上的格，注意力要落在它自己那条双曲线的 band 上 | `band`、`boxmask`（目标换成它自己的框） |

- 两套正样本都跑：`c_` = 框中心（论文原 baseline），`t_` = 框反推顶点（实验 7 的新 baseline）。
- 两个超参数开跑前定死、不调：`bias` 的 band 概率下限 0.02，`aff` 的损失权重 0.5。
- 另记一个量：测试图上，框内或 band 上的格有多少注意力落在自己那条 band 上（"注意力命中率"）。

复现检查（2026-11-30，fold 0 seed 0）：不加 Non-local 时与 `hbatbox_flipfix_abs`、`pos_boxtop` 的权重和测试预测逐位相同。

## 判断规则（开跑前定，2026-11-30）

- 主指标：网络直接输出（不做拟合定框）的 F1（验证集选阈值，IoU 0.5），AP50 一起报；5 折合并，按 seed 配对。
- **全部 arm 都跑到 10 seeds，以 10 seeds 为准**；3 seeds 的表只是先看一眼，不据此下结论（实验 8 里 3 seeds 的优势到 10 seeds 缩水过半）。
- 说"band 引导让 attention 起作用"，要 `bias_band` 或 `aff_band`（在某一套正样本上）同时满足：
  - 比无 attention 的 baseline 高，ΔF1 的 95% CI 不含 0，AP50 不降；
  - 比普通 Non-local（`nl_none`）高，ΔF1 的 95% CI 不含 0。
- 如实报告但不作为过关条件：对 box-mask 版、对不监督版、对原 band 融合。
- 拟合定框之后的数另列。

## 数据集 1 的复现（判断规则开跑前定，2026-11-30）

- 设置同实验 1 的数据集 1 第 2 轮：主 config `s224`、框中心正样本、HBAT 派生框、每轮每个 item 取一份副本；只跑在数据集 2 上有效的 `bias`（band / box-mask）和两个对照（普通 Non-local、原 band 融合 + 普通 Non-local），10 seeds。稳健性 config `s224d4gb`（检测头步长 4）这次不跑。
- 复现检查：不加 Non-local 时与 `d1_s224_abs` 的权重和测试预测逐位相同。
- 按 pipe / rebar / 全部分别报告。band 形状的结论看 **pipe**（rebar 是团状目标，band ≈ 框，是已知的边界情况）。
- 说"在数据集 1 上复现"，要在 pipe 上同时满足：
  - 网络直接输出：`bias_band` 比无 attention 高，ΔF1 的 95% CI 不含 0；
  - 加拟合定框：`bias_band` + fit 比无 attention 高，ΔF1 的 95% CI 不含 0。
- 如实报告但不作为过关条件：rebar 和全部类别、对普通 Non-local、对 box-mask 版、对现主方法（`d1_s224_abs` + fit）。

## 结果（数据集 2）

- 网络直接输出，全部 arm：[results/summary.md](results/summary.md)（3 seeds 的早期表 [results/summary3.md](results/summary3.md) 不要引用）。
- 加拟合定框：[results/fit.md](results/fit.md)；对各个对照（Voronoi 定框、原 band 融合 + 普通 Non-local、不监督）：[results/fit_controls.md](results/fit_controls.md)。

| F1（10 seeds） | 框中心正样本 | 框反推顶点正样本 |
|---|---|---|
| 无 attention | 0.472 | 0.561 |
| 原 band 融合 | 0.496 | 0.562 |
| 普通 Non-local（不用 band） | 0.503 | 0.579 |
| 原 band 融合 + 普通 Non-local | 0.532 | 0.591 |
| band 当注意力权重 | 0.542 | 0.586 |
| box-mask 当注意力权重 | 0.552 | 0.584 |
| 不监督的图当注意力权重 | 0.519 | 0.577 |
| 注意力监督到自己的 band / 框 | 0.489 / 0.509 | 0.570 / 0.572 |
| 原 band 融合 + fit（现主方法） | 0.585 | 0.579 |
| box-mask 当注意力权重 + 最好的后处理（Voronoi） | 0.574 | 0.599 |
| 原 band 融合 + 普通 Non-local + fit | 0.608 | 0.622 |
| band 当注意力权重 + fit | 0.622 | 0.618 |

强 baseline 上"原 band 融合 + 普通 Non-local + Voronoi 定框"有 0.635，但按验证集会选 fit（0.602 对 0.595），是事后看到的最高，不能引用。

## 文件

| 文件 | 作用 |
|---|---|
| [train_nl.py](train_nl.py) | 模型和训练（数据集 2：两套正样本；数据集 1：框中心） |
| [run_all.sh](run_all.sh) + [run_iwac2.sh](run_iwac2.sh) | 数据集 2 全流程：IWAC1 跑 seed 0–4，IWAC2 的镜像 `~/exp9_mirror` 跑 seed 5–9，拉回后汇总和定框 |
| [run_ds1.sh](run_ds1.sh) + [run_ds1_iwac2.sh](run_ds1_iwac2.sh) | 数据集 1 全流程，同样的分工 |
| [eval_nl.py](eval_nl.py)、[eval_d1.py](eval_d1.py) | 汇总和定框，结果在 `results/` |

两台机器同配置逐位相同（2026-11-30 抽查：数据集 2 三个 run、数据集 1 一个 run 的权重和预测 md5 一致）。

## 结果（数据集 1）

[results/ds1.md](results/ds1.md)（全部配对和选中的定框参数）。

| F1（10 seeds） | pipe | rebar | 全部 |
|---|---|---|---|
| 无 attention | 0.375 | 0.124 | 0.286 |
| 原 band 融合 + fit（现主方法） | 0.441 | 0.046 | 0.297 |
| 普通 Non-local（不用 band） | 0.386 | 0.108 | 0.286 |
| band 当注意力权重 | 0.390 | 0.133 | 0.297 |
| band 当注意力权重 + fit | 0.439 | 0.080 | 0.306 |
| 原 band 融合 + 普通 Non-local + fit | 0.449 | 0.062 | 0.303 |
| box-mask 当注意力权重 + fit / + Voronoi | 0.386 / 0.380 | 0.057 / 0.110 | 0.260 / 0.281 |

band 当注意力权重按验证集会选 Voronoi 定框（0.322 对 0.309；测试 pipe 0.420、rebar 0.111、全部 0.306）；上表按方法定义报 fit。

严格版（下限 0.001，数据集 2）：[results/summary_strict.md](results/summary_strict.md)。
