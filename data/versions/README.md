# 数据集版本与标注规则（2026-12-05）

状态标记：**✅ 现在的代码就是这样**　**⏳ 已定，还没实现**　**❓ 待确认**

---

## 一、标注源和版本

- **唯一标注源**（改标注只改这两个文件，用 HBAT 改）：
  - 数据集 1：`data/primary_roboflow/hbat/annotations.json`
  - 数据集 2：`data/additional_utilities/hbat/annotations.json`
- **官方框只读，不改**：数据集 1 是 Roboflow 的 `labelTxt`，数据集 2 是 `gt_boxes_official_aug6/`。

| 版本 | 内容 | 位置 |
|---|---|---|
| ann1 | 补标前 | commit `6c8e49472` |
| ann2 | 12-05 补漏标（数据集 1 +13 条带，数据集 2 +13 条带）；恢复 hyperbola27 补标时丢掉的那条带；044 预填近似参数 | commit `930c850` + 本次提交 |

- 标注一改就升版本号。⏳
- 导出的数据目录带版本后缀（如 `ds1_f0_s100_ann2`），旧目录不覆盖。⏳
- 每个导出目录的 `manifest.json` 记下标注文件的 sha256 和 commit。⏳
- **已有的实验结果全部基于 ann1**（11-30 导出）。

## 二、标什么、怎么标

1. 官方框里的每条双曲线都要有记录，`gt_box_id` 填这个官方框的编号。一个官方框可以套多条双曲线。
2. 官方没框、但看得清的双曲线也要标，`gt_box_id` 选 none，这类叫**补标**。
3. `param_status` 有三种：
   - `ok`：曲线和带都贴合。
   - `rough`：只能勉强贴合。
   - `unparam`：无法参数化。只在真的画不出带时才用。记录里有顶点、所属官方框，以及一组**近似参数** `unparam_params`（slope / span / thickness / tail）。
     - 近似参数单独存，**不写进 slope / span / thickness**。这样所有下游脚本仍把它当作“没有带”，不会画成 band。HBAT 里它显示为橙色虚线带，选中时载入滑块。
     - 2026-12-05 之前存的 unparam 没有近似参数：旧版 HBAT 保存时会把滑块值丢掉，选中旧记录时滑块里显示的是上一个目标的值。11 条里只有数据集 2 的 044 从 timelog 找回了它自己的值，已预填（`unparam_params_source` 注明了来源）。
     - 补参数：在 HBAT 里选中这条 → 调滑块（橙色虚线跟着变）→ 状态保持 unparam → 更新。清单和顶点提示见第七节。
     - 训练时不用这组参数（第四节：unparam 在训练里整个忽略）。存下来，是为了以后能用参数做对照分析。
4. 顶点、slope、span 只描述最浅的第一条弧。下方的振铃列用 `tail` 向下延伸，`tail` 只扩大 mask 和框。
5. **补新目标要新增一条带，不要拖动已有的带**。hyperbola27 的那条就是这样丢的。
6. 数据集 1 的副本规则：
   - 每个原图名只标 `eval_file` 那一份，另外 3 份光度副本共用这份标注。✅
   - 同一张截图的重复图只标代表图，`d1_todo.py` 会复制给其他成员（`duplicates.json`）。✅
7. 改完标注的流程：
   1. 关掉 HBAT。
   2. 数据集 1 运行 `python tools/annotation/d1_todo.py`。
   3. 运行 `python -X utf8 tools/annotation/audit_labels.py` 看核对页。
   4. 升版本号，再导出。

## 三、目标角色

每个目标只属于一种角色，**按位置自动判定，不看 `gt_box_id`**（有 9 条新带的 `gt_box_id` 挂错了框）。

- **匹配标准**：由带推出的框和官方框 IoU ≥ 0.3，或其中一个框的中心落在另一个框里。这和 `audit_labels.py` 用的是同一个标准。

| 角色 | 定义 | 数据集 1 pipe | 数据集 1 rebar | 数据集 2 |
|---|---|---|---|---|
| official | 有带，能和某个官方框匹配 | 285 | 301 | 217 |
| extra（补标） | 有带，没有官方框能匹配 | 21 | 0 | 13 |
| unparam | 只有顶点和官方框，没存带参数 | 4 | 2 | 5 |
| official_noband | 官方框里没有任何标注记录 | 4 | 0 | 0 |

official_noband 的 4 个框都出在两组重复图上：line12026_0 → line2888_0-6 有 3 个，hyperbola50 → hyperbola65 有 1 个。它们是同一张截图，但两张的官方框数不同。

## 四、每种角色怎么用（每次训练、每次评测都按这个做）

**训练**

| 角色 | 检测训练 | band mask | box mask |
|---|---|---|---|
| official | 目标（带推出的框）✅ | 带 ✅ | 框 ✅ |
| extra | 目标（带推出的框）✅ | 带 ✅ | 框 ✅ |
| unparam、official_noband | **忽略** ⏳ | **忽略** ⏳ | **忽略** ⏳ |

- **训练时的“忽略”**：这个目标的区域不算 loss，既不当目标，也不当背景。
  - 两个 arm 一起忽略：band arm 没有它，box-mask arm 也没有它，谁都不多拿数据。
  - 检测部分同样忽略：heatmap 和回归在这块区域都不算 loss。（❓ 这是按“整个目标在训练里忽略”理解的；如果你说的只是 box-mask 那个 arm 的框，检测部分就保持把它当目标。）
  - 现在的代码是：检测用官方框当目标，box-mask arm 有这个框，band arm 那里是背景（official_noband 则连检测目标都没有）。
- 忽略区单独存在导出目录的 `masks_ignore/` 里，另外 `gt_boxes.json` 里有 `boxes_train_ignore`。只有重跑用的训练脚本（`train_basic.py`、`train_nl.py`）读它们，其他旧脚本不变。

**评测：每次都出三个口径** ⏳

| 口径 | official | unparam、official_noband | extra（补标） |
|---|---|---|---|
| 忽略 | GT | 忽略区 | 忽略区 |
| 算上 | GT | GT（用官方框） | 忽略区 |
| 全部 | GT | GT（用官方框） | GT |

- “忽略”和“算上”的差别就是 unparam 和 official_noband 这 15 个目标（数据集 1 pipe 8、rebar 2，数据集 2 5）。
- “全部”是补充口径，补标也算 GT。
- 论文主表用哪个口径还没定。三个口径都按 pipe / rebar / 全部分栏报。
- **评测时的忽略区匹配规则**：
  1. 预测框先按 IoU ≥ 0.5 和 GT 一对一匹配。
  2. 剩下没匹配上的预测框，如果和某个忽略框 IoU ≥ 0.5，就从统计里拿掉：不算 TP，不算 FP。
  3. 忽略框没被检测到也不算漏检。
- band / 顶点类指标只算有带的目标（official、extra）。

## 五、图级：类别和标记

- **类别**来自划分文件：数据集 1 分 pipe / rebar，数据集 2 不分。
- **所有图都进训练和评测**。数据集 1 报 pipe、rebar、全部三栏。
- **图像标记**只用于敏感性分析，即“去掉某类图再算一次”，不改数据集。标记有 `dense_row`、`large_tail`、`flat_rebar`、`category_doubt`、`exclude`，存在 `data/image_tags/image_tags_ds1.json`。
- 类别（按图）和角色（按目标）是两件事，互不影响。每一栏都用第四节的同一套规则。补标只出现在 pipe 和数据集 2，所以“主指标 vs 全目标”的差别只会出现在这两栏。

## 六、划分

- 用 v2 划分（`data/splits/*_v2.json`）。
- 做任何新划分，都要先跑 `tools/splits/check_overlap.py` 查部分重叠。

## 七、待办

- ❓ 训练忽略是否包括检测部分（见第四节）。
- 给 11 条 unparam 补近似参数（数据集 1 6 条，数据集 2 5 条）：
  ```
  python -X utf8 tools/annotation/hbat.py --folder data/primary_roboflow/hbat/images --only data/versions/unparam_only_ds1.txt --hints data/versions/unparam_hints_ds1.json --out data/primary_roboflow/hbat
  python -X utf8 tools/annotation/hbat.py --folder data/additional_utilities/original/original_Utilities --gt data/additional_utilities/original/gt_boxes_official_aug6 --only data/versions/unparam_only_ds2.txt --hints data/versions/unparam_hints_ds2.json --out data/additional_utilities/hbat
  ```
  数据集 1 补完运行 `python tools/annotation/d1_todo.py`。
- ⏳ 实现：
  1. 角色表 `data/versions/ann2/roles_ds{1,2}.json`
  2. 带版本号的导出、`masks_ignore`、`boxes_train_ignore`
  3. `evaluate.py` 支持忽略区，每次出三个口径
  4. 训练脚本读忽略区（band mask、box mask、检测 loss）
- 两组重复图的官方框数不一致：先按 official_noband 处理。想补的话，在代表图上补带，再运行 `d1_todo.py`。
- hyperbola60 原有那条带的 `tail` 从 0 改成了 28，请确认是不是有意改的。
