# 漏标候选（2026-12-05）

由 `tools/annotation/find_missing.py` 生成。只是候选，补不补看图决定。

**怎么找的**：实验 12（v2 划分）里每张图都被没见过它的模型预测过（5 折 × 7 个结构 × 10 seeds = 每张图 70 个 run）。取每个 run 自己验证集选的阈值以上、和该图所有标注框（HBAT ∪ 官方）都对不上的框，跨 run 聚类，≥ 30% 的 run 报出的位置列为候选（A，红）。另外：官方框里没有 HBAT 带（B，橙）；数据集 2 的官方 aug1/aug2/aug4 是逐张手标的，换回原图坐标后和这张标注对不上的（C，紫）。

叠图：绿 = HBAT 框，蓝虚线 = 官方框。全部图在 `index.html`，单张在 `ds1/`、`ds2/`。

**局限**：检测器本身召回不高（ds1 F1 约 0.3），它找不到的漏标这里也找不到；rebar 太密，A 基本不报。

## 数据集 1（170 张里 13 张有候选）

| 图 | HBAT / 官方 | 候选 | 我看图的判断 |
|---|---|---|---|
| [3200](ds1/3200.png) | 1 / 1 | A1 84%, A2 31% | 可疑：A1 是一条长倾斜同相轴，像双曲线左翼也像层位 |
| [3247](ds1/3247.png) | 2 / 2 | A1 39% | 可疑：下方中部一组 ^ 形 |
| [3249](ds1/3249.png) | 6 / 6 | A1 30%, A2 46%, A3 40%, A4 30%, A5 30% | 多半不是：顶部层里的小 ^ 是振铃，整图都有 |
| [hyperbola1](ds1/hyperbola1.png) | 3 / 3 | A1 54%, A2 47% | 可疑：A2 中部交叉处有 ^ 形；A1 多半是两翼交叉 |
| [hyperbola11](ds1/hyperbola11.png) | 3 / 3 | A1 56%, A2 33%, A3 44% | 像：左下两条窄双曲线，和已标的同型 |
| [hyperbola15](ds1/hyperbola15.png) | 6 / 6 | A1 43%, A2 67% | 像：右下 A1 一条清楚的深部双曲线（A2 在它下方） |
| [hyperbola27](ds1/hyperbola27.png) | 4 / 4 | A1 39% | 像：右边缘一条，和已标的同型 |
| [hyperbola30](ds1/hyperbola30.png) | 4 / 4 | A1 39% | 可疑：第一条下方的顶点，可能是多次反射 |
| [hyperbola59](ds1/hyperbola59.png) | 2 / 2 | A1 47%, A2 41% | 可疑：顶部两条窄 ^ |
| [hyperbola60](ds1/hyperbola60.png) | 3 / 3 | A1 46% | 可疑：右侧已标那条下方 |
| [hyperbola80](ds1/hyperbola80.png) | 4 / 2 | A1 71% | 可疑：中部交叉，有一条陡翼 |
| [hyperbola81](ds1/hyperbola81.png) | 3 / 3 | A1 69% | 像：A1 一叠清楚的顶点（69% 的 run 都报） |
| [line2888_0-6](ds1/line2888_0-6.png) | 1 / 4 | B1, B2 | 像：官方 4 框、HBAT 只 1 条；左边缘两个官方框（B1、B2）是被截断的翼，没标 |

## 数据集 2（131 张里 14 张有候选）

| 图 | HBAT / 官方 | 候选 | 我看图的判断 |
|---|---|---|---|
| [004](ds2/004.png) | 1 / 1 | A1 93% | 像：左上一条清楚的双曲线（93% 的 run 都报） |
| [009](ds2/009.png) | 1 / 1 | A1 41% | 可疑：右上浅部 |
| [026](ds2/026.png) | 1 / 1 | C1 aug124 | 可疑：左下边缘，官方 aug1/2/4 三个版本都标了它 |
| [063](ds2/063.png) | 2 / 1 | C1 aug24 | 可疑：顶部层位处，官方 aug2/4 标了 |
| [102](ds2/102.png) | 1 / 1 | A1 56% | 可疑：右下角一条陡翼（单翼、截断） |
| [145](ds2/145.png) | 1 / 1 | C1 aug1 | 多半不是：只有 aug1 标了，图上很弱 |
| [192](ds2/192.png) | 1 / 1 | A1 39% | 像：右上一条（194 同位置，同一测线） |
| [194](ds2/194.png) | 1 / 1 | A1 43% | 像：同 192 |
| [208](ds2/208.png) | 2 / 2 | A1 40%, C1 aug12, C2 aug4, C3 aug4 | 像：左上 A1，官方 aug4 也标了；中部 C1（aug1/2）可疑 |
| [210](ds2/210.png) | 3 / 2 | A1 36% | 像：右上 A1 |
| [228](ds2/228.png) | 3 / 3 | A1 31% | 像：左下 A1 |
| [229](ds2/229.png) | 2 / 2 | A1 77% | 像：左侧 A1（77%） |
| [233](ds2/233.png) | 2 / 2 | A1 56%, A2 46%, C1 aug2 | 像：左侧 A1；A2 在右边已标那条上方，官方 aug2 也标了，可疑 |
| [239](ds2/239.png) | 2 / 1 | A1 51%, A2 31%, A3 36% | 像：左侧 A2；A1 右边缘、A3 上方可疑 |

## 在 HBAT 里补

数据集 1（裁剪后的 640 图，坐标与训练一致；补完运行 `d1_todo.py` 把代表图的标注复制到重复图）：
```
python tools/annotation/hbat.py --folder data/primary_roboflow/hbat/images --only data/missing_label_audit/only_ds1.txt --out data/primary_roboflow/hbat
python tools/annotation/d1_todo.py
```
数据集 2：
```
python tools/annotation/hbat.py --folder data/additional_utilities/original/original_Utilities --gt data/additional_utilities/original/gt_boxes_official_aug6 --only data/missing_label_audit/only_ds2.txt --out data/additional_utilities/hbat
```
补完后要重新导出数据集（`shared/prepare_data.py`）才会进训练。
