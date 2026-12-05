# band 的"学"与"用"：按这条线重新梳理 exp0–exp19（2026-12-04）

本页不出新数字，只把已有实验按一条逻辑链重新归类。数字以各实验 README / rounds.md 为准。
**划分版本**：exp1–exp11 和 exp1 各轮是 v1 划分（有部分重叠泄露），exp12 之后是 v2。v1 的数字只用来看方向，对外引用要用 v2 重跑的结果（见 [shared/leak_check.md](shared/leak_check.md)、[exp12_split_v2](exp12_split_v2/README.md)）。

## 0. 框架

```
L1 学会了没有 ─┐
               ├─ 同一个量（每个目标的 band coverage），分两段看
L2 学得好不好 ─┘
        │
        ▼  T 转化：band 质量提高 → 检测变好？
        │
L3 用到检测中没有
   3a 网络读不读这张图        （均匀图替换后掉不掉）
   3b 读的是形状还是"在哪"     （band vs box-mask / unsup / 伪 band / context-only）
   3c 网络外有没有用上形状     （fit / geofit 这类硬性双曲线解码）
   3d 检测依据落在哪里         （用户的原始动机：靠双曲线本身，而不是背景）
```

**元问题**：过去大部分实验只报了**平均 band IoU** 和**最终 F1**。平均 IoU 把 L1 和 L2 混在一起，最终 F1 把所有层混在一起。按目标的 coverage 到 12-03 才开始测，所以很多"band 质量"实验其实分不清自己改善的是"有没有"还是"好不好"。

---

## L1 学会了没有

| 实验 | 做了什么 | 对 L1 的回答 |
|---|---|---|
| exp1 R4 | 严格协议下的第一次测量 | attention 确实落在 band 上（IoU 0.38–0.46），即平均意义上"学会了" |
| exp1 R18 / R20 | grouped 目标分析 | 约 3/10 的重叠目标对里有一条 band **整条没画**；R20 按实例 + 翼尖加权损失只把 coverage 从顶点挪到翼尖，整条缺失的数量不变 |
| exp1 R22 | 比较 unet head 和 conv head 的缺失 | unet head 缺失更多（28.2 对 21.3 / 70），所以分辨率不是原因 |
| exp1 R24 | attention 损失按 visibility 加权 | weak 目标的 coverage 不变，band + fit 下降 0.040 |
| exp3 YOLO | 在预训练 YOLOv8s 上加 band 监督 | 预测 band IoU 0.47，和 CenterNet 同一水平：检测器变强也学不会 |
| **12-03 per-target 诊断**（exp12 v2，ds2） | 第一次按目标测 coverage | 17% 的目标 < 0.1，30% < 0.25。按 A–D 分型：A 无响应 16、B 只有顶点 14、C 画到邻居上 12、D 零散 22。coverage < 0.1 的组里 44% 是 weak（≥ 0.5 的组里为 0）；36 个里 33 个在每个 seed 都失败 |

**结论**：L1 上没有任何方法起过作用。失败集中在弱目标和有近邻的目标上，表现为固定在那些目标上、与 seed 无关，更像是数据本身决定的。
**空白**：没有一个实验是直接针对 L1 设计的。合成双曲线、在无标注 B-scan 上自训练、带物理意义的增广（水平拉伸等）都还没试。exp18 aux、EMA、FPN 有没有改善 coverage < 0.25 的那批目标也还没查。

## L2 学得好不好

### L2-i 改结构或损失（全部是"平均 IoU 小涨，或者不涨"）

| 实验 | 改动 | 测试集 band 质量 |
|---|---|---|
| exp1 R10 | λ 扫描、gate fusion | IoU 几乎不随 λ 变 |
| exp1 R16 | U-shaped decoder | 训练 0.54 → 0.76，测试只 0.38 → 0.42 |
| exp1 R14 | 按实例做尺度归一化 | 0.48，不再随目标大小变化 |
| exp8 | 换 fusion 位置、strip conv、在 attention head 上加 Non-local | 测试 IoU 仍在 0.38–0.40 |
| exp17 R8 | clDice、strip pooling | IoU +0.00–0.05，骨架 precision 上升，骨架 recall 不变 |
| exp17 R10 | flip-TTA、EMA、dropout | EMA 让 IoU +0.03 |
| exp17 R11 | 软目标（signed distance、面积比例） | sft **第一次让骨架 recall 上升**（+0.012 / +0.035 / +0.027），IoU 持平 |
| exp19 R1 | FPN 多尺度 + deep supervision | IoU **+0.04–0.08**，是结构改动里最大的一次 |
| exp19 R2 | 距离场 Geometry Head | 不帮 region map |
| exp19 R4 | 按实例监督（不做 OR 合并） | 按实例的 mask IoU 0.647 对 0.577，泄漏 1.8% 对 6.7% |

### L2-ii 改数据（只改 attention 监督）

| 实验 | 改动 | 测试集 band 质量 |
|---|---|---|
| exp1 R9 | 减少数据 | IoU 0.38 → 0.33，23 张图时 band 学不出来 |
| exp18 gate | 先预训练，再微调 | 微调后预训练的效果被冲掉（±0.002） |
| exp18 R2–R4 | 每步多加一个只算 attention 损失的 aux batch（ds2 增广 + ds1 pipe） | 混合 batch 时 IoU +0.026；纯增广 +0.035；ds1 单独作 aux 会因 BN 统计量受损，冻结 BN 后变为 +0.020 |

### L2-iii 监督从哪来（这是 L2 的另一面：多准的监督才够）

| 实验 | 对比 | 结论 |
|---|---|---|
| exp2（R21） | 15 档标注扰动 | 厚度 ×0.5–×1.25 和实测的标注误差都不敏感；跨度 ±25% 最敏感（−0.047） |
| exp16 | 伪 band（由 HBAT 框反推的弧）对手标 band | + fit 后打平，所以"双曲线形的监督"就够，手标没有额外价值 |
| exp6 | boxarc（框反推的弧）对 band | 教"看哪里"的准确度相同（测试 4.0 px 对 4.0 px） |
| exp0 | band 目标对 box 伪目标 | +0.030（7/3），曲线检测器 |

### L2-iv 几何精度（检测 F1 测不到的那部分质量）

| 实验 | 结论 |
|---|---|
| exp1 R17 | 参数化头上 band 标注让顶点误差 4.1 → 3.3 px，单翼目标 recall +0.066 |
| exp3 YOLO R3 | 对被图像边缘截断的双曲线，从预测 band 拟合出的 slope 误差 ×1.09，用框推是 ×1.24，box-mask 是 ×2.15 |
| exp0 | hough 聚合让 slope 误差 −26% |
| exp19 R1 | band 训练的 geometry：顶点 3.3–4.1 px 对 box-mask 的 6.0–7.2 px，slope 误差约低 30% |

**结论**：L2 的瓶颈是泛化差距：训练 IoU 0.57–0.9，测试 0.35–0.42。exp17 xfr 用交叉拟合的图训练 reader，排除了"训练和测试的图不一致"这个解释。结构改动最多带来 +0.08（FPN）；数据侧只有 exp18 有效（+0.02–0.035）。**几何精度是 band 一个稳定、并且 box 做不到的优势**，但它不体现在检测 F1 上。

---

## T 转化：质量提高了，检测会变好吗

| 证据 | 方向 |
|---|---|
| 真实 band 当上限：exp1 R7 fusion 只有 +0.03；R6 box refinement +0.11；R15 grouped 目标 +0.141；exp6 oracle 读取 +0.22；exp8 真实 band 走 ① +0.095；pbst 换 GT 图 0.55 → 0.71；cwa 列读出的框 IoU 0.74 对 0.43 | **会**，而且空间很大（但要看通路：fusion 的上限很小） |
| 12-03：同一个目标，band 画得更好的 seed，band + fit 命中 +0.078；fit 的增益随 coverage 从 −0.01 升到 +0.14 | **会**（按目标看） |
| exp18 纯增广 IoU +0.035 → fit F1 +0.002；EMA +0.03 → 不稳定；FPN +0.04–0.08 → fit 不显著；clDice、软目标 → 平；exp19 R4 按实例的 mask 更好 → 检测不变 | **不会**（按平均值看） |
| exp18 混合 aux → + fit +0.034（新 seed 复现） | 会，但 box-mask 臂也涨，增量是否 band 专属不确定 |
| exp3 YOLO：真实 band + fit 只 +0.016（上限 +0.035） | 检测器越强，转化空间越小 |

**两边并不矛盾的一种解释（未验证）**：平均 IoU 的提升落在本来就学会了的目标上，而对 coverage < 0.25 的 30% 目标没有改善。另一种可能是：只有接近 GT 的大幅提升才转化，+0.03–0.08 不够。**这是现有数据能直接检查的第一件事。**

---

## L3 用到检测中没有

### 3a 网络读不读这张图

| 方法 | 均匀图替换的影响 | 结论 |
|---|---|---|
| 论文原 concat fusion（exp15、exp17、exp19） | < 0.005 | **不读** |
| exp1 R7 / R8：真实 band 走 fusion、extent | 上限 +0.03 / +0.043 | 这条通路只传过来 R6 的四分之一 |
| exp15 读取器 pbt / pbtr / csx / hta / nlb；exp16 Version A | −0.20 | 读 |
| exp17 abx | −0.033 / −0.036（ds1 new 为 0） | 读 |
| exp17 pbst（新 seed 30–39） | −0.23 到 −0.31 | 读 |
| exp19 R6 fpl、R7 bcr | −0.045 / −0.068 | 读 |
| exp19 R5 方向场 / affinity | 消融 ≈ 0 | tangent 场准确（约 5°），但检测器不用 |
| exp6 read_band | 换成真实模板 0.503 → 0.500 | 没学会依赖准确的点 |

### 3b 读的是形状，还是只是"在哪"

| 实验 | band 对 box-mask / unsup / 伪 band / context 对照 | 结论 |
|---|---|---|
| exp1 R13 | 任意 dense 监督都能多检出几个目标；band 形状专属的增益只在 refinement 上（+0.025，7/3） | "在哪" |
| exp1 R14 | 不用 band 的 stage 2 +0.159；band − plain +0.012，band − unsup −0.001 | 框回归从图像学到的和从 band 读到的一样多 |
| exp4 | unsup ≈ band（+0.006）；SE / CBAM / CA ≈ band fusion；Non-local > band fusion | 模块层面没有 band 专属的增益 |
| exp6 | read_band ≈ read_free / read_box / read_boxarc | "在哪" |
| exp9 | 用 band 加权 key ≈ 普通 Non-local；box-mask 打平 | "在哪" |
| exp15 | 读取器上 box-mask、unsup 一样好 | 增益来自读取器的结构 |
| exp16 | ctxf ≈ reader，ctxb ≥ reader | **网络层面的增益来自多出的 context 分支，不是 attention 图** |
| exp17 abx / abm / abn / xfr / cwa | band ≈ box-mask（abx 由结构决定），其余没过验证集筛选 | "在哪" |
| exp17 pbst（新 seed） | band − box-mask：+0.002 / **+0.025** / −0.002 | 只在 ds2 上有一点 |
| exp19 R7 bcr | band − box-mask 网络输出 +0.064（3 seeds）；但 band 网络输出 = 论文主方法，box-mask 版低于 baseline | **第一个网络内 band 专属的差别**，还没超过已有方法，需要 10 seeds × 3 个设置 |
| exp3 YOLO | 框内的 band 值区分 TP / FP 的 AUC 0.50 | 打分用不上 |
| exp0 | band 目标 > box 伪目标 +0.030（7/3） | 曲线检测器上有一点 |

**为什么网络不读形状（三个原因，证据都有）**：
1. **信息冗余**：HBAT 框就是 band 的外接矩形；70% 没被截断的目标，用框就能把 slope 推到 3% 以内（exp3 R3）。对框 F1 来说，形状提供的额外信息本来就少。
2. **预测 band 不够好**：给真实 band 时网络内的通路都能用上形状（exp6 oracle、exp8、pbst GT、cwa GT），换成预测 band 就不行。所以 3b 的失败有一部分其实是 L2 的失败。
3. **网络没被训练去依赖准确的形状**（exp6 交换实验）；交叉拟合（xfr）也没能解决。

### 3c 网络外有没有用上形状（fit 一类硬解码）

| 实验 | band + fit | 对 box-mask + 同一 fit |
|---|---|---|
| exp1 R18（v1） | 0.472 → 0.585，+0.112 | +0.086（10/0） |
| exp1 R19（v1） | 每个训练比例都赢 | +0.046–0.055 |
| exp12（v2）ds2 | +0.117 | +0.083 |
| exp12 ds1 new pipe | +0.086 | 成立 |
| exp12 ds1 old | — | +0.015 n.s.（**脆弱**） |
| exp4 | 不监督的图 + fit 只有 0.466 | fit 需要 band 监督 |
| exp16 | band + fit 对 unsup + fit +0.049 / +0.081 / +0.037；伪 band ≈ 手标 band | 关键是双曲线形的监督 |
| exp1 R22 | "解释掉再拟合"是第一个只对 band 有效的配对规则（+0.01） | 按验证集统一选规则时选不中 |
| exp19 geofit | 解码增益大，但 box-mask + geofit 更好（−0.02 到 −0.03） | **不是 band 专属** |

**fit 的增益在这些边界条件下会消失**：
- exp7：正样本放在框顶（≈ 顶点）时 baseline +0.09，band + fit 只剩 +0.019（v1）/ +0.030（v2），即 fit 的大部分增益是在修 baseline 的正样本分配问题。
- exp3 YOLO：预训练 YOLO 上 fit 下降 0.029。
- ds1 rebar：目标像团块，fit 反而有害。
- exp19：用官方 GT 框时，ds1 old 上的方向反过来。
- 增益小于约 0.03 的结论，换阈值协议就可能翻号（见 f1 敏感性检查）。

### 3d 检测的依据落在哪里（用户的原始动机）

| 实验 | 结论 |
|---|---|
| exp10 梯度探针 | 证据落在目标自己 band 上的比例：baseline 0.556 ≈ 原 band fusion 0.555；Non-local 各变体 0.36–0.39（更依赖 band 外）。原 fusion 区分目标和抹掉背景后的 AUC +0.025 |
| exp13 | 强制证据落到 band 上：比例 0.557 → 0.680，但 F1 −0.05；band 加权局部平均无效 |
| exp5 / exp15 信号编辑 | 所有模型（含 baseline）在抹掉目标自己的回波后掉 70–80%，换背景只掉约 0.05；几乎不靠上下文"脑补" |

**结论**：在 ds2 上看不到"baseline 靠背景识别"的现象，所以 band 在这一层没有可修的问题。F1 提升最大的那类方法（Non-local）恰好更依赖 band 外的信息。

---

## 一页总图

```
L1 有没有   ✗  30% 目标学不会；没有任何方法改变过；看起来由数据决定        ← 断点①
L2 好不好   △  泛化差距；结构改动最多 +0.08 IoU，数据侧 +0.03
              ✓ 几何精度（顶点、slope）稳定优于 box，但 F1 测不到
T  转化     ?  真实 band 当上限时空间很大；平均 IoU +0.03–0.08 没有转化；按目标看有转化
L3a 读图    ✓  读取器类结构都读（论文原 fusion 不读）
L3b 读形状  ✗  几乎都只当"在哪"用；唯一例外 bcr（3 seeds）、pbst ds2 +0.025       ← 断点②
L3c fit     ✓  唯一稳定的 band 专属增益；在强基线、框顶正样本、团块目标上缩小或消失
L3d 依据    —  baseline 本来就不靠背景，这一层没有可修的问题
```

**完整的通路只有一条**：band（在学会了的那些目标上）→ 硬性双曲线解码（fit）→ 检测。两个断点：
- **断点①** 卡住了通路的入口：30% 目标没有 band，fit 无从做起。
- **断点②** 让网络内的"attention"说法站不住：网络学到了"在哪"，box-mask 也能给出这个。

断点②的一部分原因可能来自 L2：给真实 band 时网络内的通路能用上形状。所以两个断点并不完全独立。

## 没测过、按这条线最值得先做的

1. **T 的按目标检查（不用训练，只需推理和分析）**：EMA、FPN、exp18 aux 的 IoU 提升，按 coverage 分组后落在哪一段？如果集中在已学会的目标上，就说明方向应该转向 L1。
2. **L1 的直接手段**：合成双曲线、无标注数据自训练、带物理意义的增广。目前一个都没做。
3. **L3b 的 bcr**：在 fpl（FPN）基础上加 routing，再做 10 seeds × 3 个设置的复现。这是唯一显示网络内 band 专属差别的候选。
4. **L2-iv 作为论文的价值点**：几何精度（顶点、slope 对应速度）是 band 一个 box 做不到的优势，可以作为补充指标报告，不必只靠 F1 支撑。
