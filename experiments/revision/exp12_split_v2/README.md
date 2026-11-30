# 实验 12：在不泄露的划分（v2）上重跑核心结果

**为什么**：2026-11-30 发现原划分里有部分重叠的截图跨了训练 / 测试（同一测线的不同截取窗口；数据集 1 17 个、数据集 2 11 个测试原图，见 [data/splits/README.md](../../../data/splits/README.md) 末节）。v2 划分把这 30 对看图确认的重叠图强制并进同一组，再用原来的规则（同种子、同阈值、同分层）重新分 5 折（`tools/splits/make_splits.py --overlap data/splits/overlap_confirmed.json --suffix _v2` → `data/splits/*_v2.json`）。不加强制合组时脚本逐字节复现 v1。v2 里确认的 30 对全部同组；跨划分的只剩看图排除的 4 对（只是水平地层相似）。

## 做什么

在一个独立工作副本（IWAC1 `~/split_v2_mirror`，数据目录指向本仓库，`data/splits` 换成 v2；IWAC2 同路径）里重新导出数据、重训、定框，原仓库的数据和已有结果都不动。全部用 [../exp9_band_guided_nl/train_nl.py](../exp9_band_guided_nl/train_nl.py)（`--method off` 与实验 1 / 实验 7 的训练逐位相同）。

| 设置 | 前缀 | 数据 |
|---|---|---|
| 数据集 2，框中心正样本（论文原 baseline） | `c_` | `ds2_f*_s100_hbatbox` |
| 数据集 2，框反推顶点正样本（实验 7） | `t_` | 同上 |
| 数据集 1，新标注，s224 | `d1_s224_` | `ds1_f*_s100_hbatbox` |
| 数据集 1，旧标注（实验 11） | `d1old_` | `ds1old_f*_s100_hbatbox` |

每个设置 7 组：无 attention（`off_none`）、原 band 融合（`off_band`）、原 box-mask 融合（`off_boxmask`）、普通 Non-local（`nl_none`）、原 band 融合 + 普通 Non-local（`nl_band`）、band 当注意力权重（`bias_band`）、box-mask 当注意力权重（`bias_boxmask`）。5 折 × 10 seeds，共 1400 个 run。带 attention 图的 5 组再走拟合定框和 Voronoi 定框（实验 1 同一网格，合并验证集选参）。

这次不重跑的：标注敏感性（实验 2）、通用注意力模块（实验 4）、数据效率（Round 19）、检测器对比（实验 3）、实验 0 / 5 / 6 / 8 / 10、scale control。

## 要报告的比较（开跑前定，2026-11-30）

以 10 seeds 为准，按 seed 配对，报 ΔF1 和 95% CI，和 v1 的数并排：
- 主方法（原 band 融合 + fit）对无 attention、对 box-mask + fit、对 box-mask + Voronoi；
- band 融合单独（网络直接输出）对无 attention；
- band 配 Non-local（网络直接输出、加 fit）对无 attention、对普通 Non-local、对主方法、对 box-mask 版；
- 数据集 1 按 pipe / rebar / 全部报告，band 形状的结论看 pipe。

v1 的结论在 v2 上是否成立，按同样的 CI 标准判断；数字变了就以 v2 为准。
