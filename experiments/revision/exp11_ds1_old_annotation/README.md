# 实验 11：数据集 1 用旧标注重跑

**问题**：数据集 1（Roboflow）换回原论文时期的旧标注（`data/primary_roboflow/selected_318_hbat`），同样的协议下结果怎样？

**答案（2026-11-30，5 折 × 10 seeds，[results/old.md](results/old.md)）**

1. **现主方法在旧标注上复现**：无 attention 0.492 → band 融合 + fit 0.578，+0.086 [+0.066, +0.103]（10/0）；对 box-mask + fit（0.537）+0.041（8/2），对 box-mask + Voronoi 定框（0.478，按验证集选中的 box-mask 做法）+0.100（10/0）。
2. **band 融合单独用没有提升**（0.485，−0.007，不显著），和新标注、数据集 2 一致。
3. **band 配 Non-local**：网络直接输出 0.516，对无 attention +0.024 [+0.006, +0.041]（8/2），对普通 Non-local（0.495）+0.021（6/4，AP50 +0.046，9/1）；加 fit 0.598，对无 attention +0.106（10/0），对现主方法 +0.020 [+0.002, +0.038]（6/4，勉强显著）；对"原 band 融合 + 普通 Non-local + fit"（0.582）+0.016（不显著）。
4. 和新标注的 pipe（无 attention 0.375、现主方法 0.441、band 配 Non-local + fit 0.439）相比，旧标注上各方法的数值和提升都更大，但测试集不同（106 对 145 个原图，目标更少），不能说明旧标注更好。

| F1（10 seeds） | 网络直接输出 | + Voronoi 定框 | + fit |
|---|---|---|---|
| 无 attention | 0.492 | — | — |
| 普通 Non-local（不用 band） | 0.495 | — | — |
| 原 box-mask 融合 | 0.468 | 0.478 | 0.537 |
| 原 band 融合 | 0.485 | 0.538 | 0.578 |
| box-mask 当注意力权重 | 0.499 | 0.507 | 0.530 |
| 原 band 融合 + 普通 Non-local | 0.513 | — | 0.582 |
| band 当注意力权重 | 0.516 | 0.576 | 0.598 |

5. **泄露核查（[results/leak.md](results/leak.md)、[../shared/leak_check.md](../shared/leak_check.md)）**：结构上没有问题（原图、来源组、副本都不跨划分，划分用的相似度最大 0.745 < 0.75）。但更严的检测发现 `line` 系列有同一测线的部分重叠窗口跨了划分，旧标注的测试集里涉及 17 个原图中的若干个（162 个测试目标里 18 个）。去掉这些测试图后：现主方法对 baseline +0.086 → +0.080，band 配 Non-local + fit 对现主方法 +0.020 → +0.019，结论不变。

## 设置

- 旧标注：HBAT 格式（顶点、slope、span、厚度），106 个原图 × 3 份副本 = 318 张，全部是 pipe，162 个目标（每个原图 1.5 个）。同样这 106 个原图，现在的新标注有 188 个目标（17 个原图多标了目标）。
- 数据导出（[prepare_old.py](prepare_old.py) → `shared/datasets/ds1old_f*_s100_hbatbox`）：
  - 划分用现在数据集 1 的同一份（按来源分组 5 折），只保留有旧标注的 106 个原图；每折测试 16–28 个原图，5 折合并 106 个原图、162 个目标。
  - 旧标注在原图坐标系里（带坐标轴的截图），所以不做现在的绘图区裁剪。
  - 检测框 = 旧 band 标注推出的框，一条双曲线一个。没有旧标注的原图不进训练、验证、测试。
- 其余同数据集 1 第 2 轮和实验 9：224 输入、框中心正样本、翻转、每轮每个原图取一份副本，5 折 × 10 seeds，阈值在合并验证集上选。
- 7 个 arm（都用 [../exp9_band_guided_nl/train_nl.py](../exp9_band_guided_nl/train_nl.py)，不加 Non-local 时与实验 1 的训练逐位相同）：无 attention、band 融合、box-mask 融合、普通 Non-local、band 融合 + 普通 Non-local、band 当注意力权重、box-mask 当注意力权重；带 attention 图的再走拟合定框和 Voronoi 定框（同网格，合并验证集选参）。

## 要报告的比较（开跑前定，2026-11-30）

以 10 seeds 为准，按 seed 配对，报 ΔF1 和 95% CI：
- 现主方法（band 融合 + fit）对无 attention；
- band 配 Non-local（网络直接输出、加 fit）对无 attention、对现主方法、对普通 Non-local；
- 对应的 box-mask 对照。

和新标注结果（实验 9 的 `results/ds1.md`，pipe 一列）并排列出，但两者的测试集不同（旧标注 106 个原图，新标注 pipe 145 个），不能直接相减。

注意：旧标注只标了每张图里的一部分双曲线，没标的真实双曲线被检出时会算作误检。

## 文件

| 文件 | 作用 |
|---|---|
| [prepare_old.py](prepare_old.py) | 用旧标注导出 `shared/datasets/ds1old_f*_s100_hbatbox` |
| [run_old.sh](run_old.sh) | 全流程：IWAC1 seed 0–4，IWAC2 镜像 seed 5–9，拉回后定框、汇总 |
| [eval_old.py](eval_old.py) | `prefit`（拟合缓存，可两台机器各算一头）、`build`（全部变体同时选参）、`table` |
| [takeover.sh](takeover.sh) | 这一轮中途让 IWAC2 帮算拟合缓存用的脚本；其中接管选参的一步当时没有生效（脚本被自己的 pkill 误杀，已修），所以选参仍按 run_old.sh 的两批顺序跑完 |

两台机器同配置逐位相同（抽查 `d1old_bias_band` f0 seed0 的预测 md5）。
