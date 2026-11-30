# 实验 7：把负责检测的格子挪到曲线上

**问题**：现在只有框中心那一格负责判断有无和回归框，而双曲线的框中心大多是背景（79% 的目标在那一格 band 值为 0）。把正样本放到 band 上，检测会不会变好？好处是不是只有 band 标注给得出？

band 只在训练时用来选正样本；推理时不画 band。

## 设计

检测器是实验 1 的 baseline（无注意力），只改正样本分配（[train_pos.py](train_pos.py)）。

| arm | 正样本格 | 对照关系 |
|---|---|---|
| `pos_center` | 框中心格（现状） | 起点 |
| `pos_apex` | band 顶点 | |
| `pos_boxtop` | 框反推的顶点 | apex 的对照 |
| `pos_band` | band 中心线经过的所有格 | |
| `pos_boxarc` | 框反推的弧经过的所有格 | band 的对照 |
| `pos_box` | 框内所有格 | band 的对照 |

- 正样本格回归框宽高和框中心相对本格的偏移（不限 ±0.5 格）。
- 一个目标有 K 个正样本格时每格权重 1/K，损失按目标数归一化；K = 1 时与原损失相同。
- 推理时所有 arm 都做框 NMS（IoU 0.5），每图最多保留 50 个。
- 数据、顺序、翻转、初始化、轮数与 `hbatbox_flipfix_none` 相同（`--workers 1`）。

## 判断规则（开跑前定，2026-11-29）

- 主指标：F1（验证集选阈值，IoU 0.5）和 AP50，5 折合并，3 seeds，按 seed 配对。
- 进入下一步（补到 10 seeds）要同时满足：
  - `pos_apex` 或 `pos_band` 比 `pos_center` 高 ≥ 0.03（F1）；
  - 该 arm 比它的框对照（apex 对 boxtop；band 对 boxarc 和 box）高 ≥ 0.03（F1）。
- 否则如实记录，停。

## 检查

`pos_center` 的训练应与实验 1 的 `hbatbox_flipfix_none` 逐位相同（推理的偏移不限幅、多了 NMS，所以检测结果可以略有不同）。

## 结果（2026-11-29，3 seeds，[results/summary.md](results/summary.md)）

检查通过：`pos_center` f0_seed0 的权重与 `hbatbox_flipfix_none` 逐位相同（最大差 0）。训练集正样本格落在 band 上的比例：center 0.25、apex 1.00、boxtop 0.93、band 1.00、boxarc 0.93、box 0.55。

| arm | F1 | AP50 |
|---|---|---|
| `pos_center`（现状） | 0.472 | 0.385 |
| `pos_apex` | 0.553 | 0.485 |
| `pos_boxtop` | 0.573 | 0.508 |
| `pos_band` | 0.548 | 0.471 |
| `pos_boxarc` | 0.523 | 0.460 |
| `pos_box` | 0.545 | 0.471 |
| 参照：band + fit（同 3 seeds） | 0.576 | 0.518 |

**判断规则未过**：apex 对 boxtop −0.019（0/3）；band 对 boxarc +0.024（3/0）、对 box +0.003。停，不补 10 seeds。

**结论**
- 框中心做正样本是 baseline 的一个弱点：换掉后 F1 +0.05 到 +0.10（对现状都是 3/0）。
- 这个提升不需要 band 标注：只用框的 `pos_boxtop` 最高。
- R@2（IoU 0.3）几乎不变（0.716 → 0.727–0.737）：提升来自框更准和排序 / 误检更少，不是固定预算下多找到目标。
- `pos_boxtop`（单阶段、只用框、无后处理拟合）与 band + fit 在这 3 seeds 上持平。band + fit 能否在改好的 baseline 上继续叠加，还没测。

## 第 2 步：改好的基线上，拟合定框还能不能叠加（2026-11-29）

新基线 = `pos_boxtop`（用户指出框反推顶点与 band 顶点基本是同一个点：两翼完整目标中位相距 1.5 px）。在它上面加 band 融合（`pos_boxtop_abs`）和 box-mask 融合（`pos_boxtop_boxmask`），走实验 1 同一套后处理和选参（[eval_fit.py](eval_fit.py)），10 seeds。

**判断规则（开跑前定）**：说"band + fit 在改好的基线上仍成立"，要它同时比 (a) 新基线 `pos_boxtop`、(b) box-mask 融合的最好后处理 高，且配对 ΔF1 的 95% CI 不含 0。

框是 HBAT 派生框（由 band 标注算出），本结果不说明独立框标注下的情况。

### 结果（10 seeds，[results/fit.md](results/fit.md)）

检查：`--pos center --mode abs` f0_seed0 的权重与 `hbatbox_flipfix_abs` 逐位相同。

| 方法 | F1 | AP50 |
|---|---|---|
| 旧基线（框中心） | 0.472 | 0.371 |
| 旧 band + fit | 0.585 | 0.541 |
| 新基线 `pos_boxtop` | 0.561 | 0.489 |
| 新 fusion（band / box-mask） | 0.562 / 0.573 | 0.488 / 0.508 |
| 新 band + fit | 0.579 | 0.531 |
| 新 box-mask + Voronoi（box-mask 最好做法） | 0.578 | 0.543 |
| 新 band + Voronoi（事后看到的最高） | 0.602 | 0.562 |

**判断规则未过**：新 band + fit 对新基线 +0.019 [−0.005, +0.049]（5/0/5），对 box-mask 最好做法 +0.001 [−0.019, +0.017]。

- 改好的基线上，拟合定框基本没有额外作用（旧基线上是 +0.112，10/0）。两者修的很可能是同一件事（框画不准）。
- band + Voronoi 对新基线 +0.042 [+0.023, +0.059]（9/1），对 box-mask + Voronoi +0.024 [+0.005, +0.043]（7/3）。但按验证集会选 fit（0.580 对 0.575），这一行是事后挑出来的，不能当结论，需要在别的设置上复核。
- 只在 HBAT 派生框上做过；官方框（独立标注）没测。
