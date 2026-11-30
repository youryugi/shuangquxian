# 大修看板

自动生成，不要手改。改卡片后运行 `python board.py`。用法见 [README.md](README.md)。

实验：✅ 有结果　🟡 进行中　❌ 未做　｜　写作：✅ 已跟上　⚠️ 上游改过　❔ 未确认　— 空

## 待处理（1）

- [A-R1-4](writing/07-response.md#L58) 的中文还没确认（看过后运行 `python board.py ok A-R1-4`）

## 1. 要守住的说法

| 说法 | 现状 | 谁在质疑 | 手上的实验 | 还要做 | 落点 |
|---|---|---|---|---|---|
| [C01](claims.md#L9) HBAT 是有用的标注工具 | **部分** | R1-4, R2-4 | ✅[E10](evidence.md#L63) ❌[E13](evidence.md#L81) ✅[E14](evidence.md#L87) ❌[E24](evidence.md#L147) ✅[E25](evidence.md#L153) ✅[E26](evidence.md#L161) ❌[E27](evidence.md#L167) | 半自动候选功能、计时、同预算估算；核对官方框评估。 | [W-INTRO-3](writing/01-intro.md#L25) [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) |
| [C02](claims.md#L24) 显式几何监督的 attention 提升检测 | **部分** | R1-1 | ✅[E02](evidence.md#L15) ✅[E03](evidence.md#L21) ✅[E05](evidence.md#L33) ❌[E06](evidence.md#L39) 🟡[E20](evidence.md#L123) 🟡[E21](evidence.md#L129) 🟡[E22](evidence.md#L135) ✅[E26](evidence.md#L161) | 路线 A，把 fit 写成方法的一部分（现在就能写）。路线 B，让网络自身用上 band（exp6 密集监督还没试；exp0、exp5 是另两条）。 | [W-ABS](writing/00-abstract.md#L3) [W-INTRO-2](writing/01-intro.md#L14) [W-INTRO-3](writing/01-intro.md#L25) [W-EXP-SHAPE](writing/04-experiments.md#L25) [W-DIS-GAIN](writing/05-discussion.md#L3) |
| [C03](claims.md#L38) 有限数据下、各训练比例都提升 | **部分** | R2-5, R2-6, R2-8 | ✅[E02](evidence.md#L15) ✅[E04](evidence.md#L27) 🟡[E15](evidence.md#L93) | 取决于 C02 走哪条路线；走 B 则要重跑这张表。 | [W-ABS](writing/00-abstract.md#L3) [W-EXP-MAIN](writing/04-experiments.md#L14) [W-CON](writing/06-conclusion.md#L3) |
| [C04](claims.md#L52) 优于通用注意力模块 | **部分** | R1-3, R2-3 | ✅[E07](evidence.md#L45) | 路线 B 有新方法时重比；“更少误检和漏检”按新结果的 P / R 核对。 | [W-ABS](writing/00-abstract.md#L3) [W-EXP-COMP](writing/04-experiments.md#L36) [W-CON](writing/06-conclusion.md#L3) |
| [C05](claims.md#L66) 结果更稳定 | **还没** | R2-8 | ✅[E04](evidence.md#L27) 🟡[E15](evidence.md#L93) | 改看“每个 seed 都赢”（配对 10/0/0）是否足以表达可靠性。 | [W-EXP-MAIN](writing/04-experiments.md#L14) [W-CON](writing/06-conclusion.md#L3) |
| [C06](claims.md#L80) 换一个数据集也有效 | **部分** | R2-7, R2-8 | 🟡[E16](evidence.md#L99) 🟡[E15](evidence.md#L93) | 查 s224d4gb 为什么没复现。 | [W-ABS](writing/00-abstract.md#L3) [W-EXP-D1](writing/04-experiments.md#L82) |
| [C08](claims.md#L94) 弱、不完整、畸变目标少漏检 | **部分** | R2-10, R2-1, R2-2 | 🟡[E11](evidence.md#L69) 🟡[E22](evidence.md#L135) | weak 是主要缺口（信号编辑造弱目标是一条路，目前不迁移到真实 weak）。 | [W-EXP-HARD](writing/04-experiments.md#L47) [W-DIS-LIMIT](writing/05-discussion.md#L14) [W-CON](writing/06-conclusion.md#L3) |
| [C09](claims.md#L108) attention 对准双曲线结构 | **部分** | R2-2 | ✅[E23](evidence.md#L141) ❌[E12](evidence.md#L75) | 随机抽样图和失败案例。 | [W-EXP-HARD](writing/04-experiments.md#L47) |

让步和跟着改的地方：

| 说法 | 类型 | 意见 | 实验 | 落点 |
|---|---|---|---|---|
| [C07](claims.md#L122) 增益与数据集特性无关 | 让步 | R2-7 | 🟡[E16](evidence.md#L99) ❌[E17](evidence.md#L105) | [W-INTRO-3](writing/01-intro.md#L25) |
| [C10](claims.md#L133) 数据筛选与随机划分 | 跟着改 | R2-1, R2-5, R2-6 | 🟡[E01](evidence.md#L9) | [W-EXP-DATA](writing/04-experiments.md#L3) |
| [C11](claims.md#L143) 网络结构与推理流程 | 跟着改 | R1-1, R2-3 | ✅[E02](evidence.md#L15) | [W-MET-2](writing/03-method.md#L16) |
| [C12](claims.md#L153) 对 λ 不敏感 | 跟着改 | R2-9 | 🟡[E18](evidence.md#L111) | [W-EXP-LAMBDA](writing/04-experiments.md#L71) |
| [C13](claims.md#L164) 与现有几何感知方法的区别 | 跟着改 | R2-3 | — | [W-REL](writing/02-related.md#L3) |
| [C14](claims.md#L174) 跨数据集零样本迁移 | 跟着改 | R2-7 | ❌[E17](evidence.md#L105) | [W-EXP-D1](writing/04-experiments.md#L82) [W-DIS-TRANS](writing/05-discussion.md#L25) |

## 2. 要应对的审稿意见

| 意见 | 要点 | 打法 | 实验 | 牵动的说法 | 正文落点 | 回复信 中 / EN |
|---|---|---|---|---|---|---|
| [EIC](comments.md#L5) | 两个文件 + 加强 Discussion | 写作 | — | — | [W-DIS-GAIN](writing/05-discussion.md#L3) [W-DIS-LIMIT](writing/05-discussion.md#L14) [W-DIS-TRANS](writing/05-discussion.md#L25) | [A-EIC](writing/07-response.md#L3) — — |
| [AE](comments.md#L13) | 五个关键问题 | 写作 | — | — | 不需要 | [A-AE](writing/07-response.md#L14) — — |
| [R1-1](comments.md#L22) | 增益来自几何先验还是像素级监督 | 做实验 | ✅[E03](evidence.md#L21) ✅[E05](evidence.md#L33) ❌[E06](evidence.md#L39) | [C02](claims.md#L24) [C11](claims.md#L143) | [W-MET-2](writing/03-method.md#L16) [W-EXP-SHAPE](writing/04-experiments.md#L25) [W-DIS-GAIN](writing/05-discussion.md#L3) | [A-R1-1](writing/07-response.md#L25) — — |
| [R1-2](comments.md#L30) | 条带参数在复杂真实条件下的适应性 | 做实验 + 承认局限 | ✅[E10](evidence.md#L63) 🟡[E11](evidence.md#L69) 🟡[E16](evidence.md#L99) | — | [W-MET-1](writing/03-method.md#L3) [W-EXP-HARD](writing/04-experiments.md#L47) [W-EXP-ANNOT](writing/04-experiments.md#L58) [W-DIS-LIMIT](writing/05-discussion.md#L14) | [A-R1-2](writing/07-response.md#L36) — — |
| [R1-3](comments.md#L38) | 与代表性 GPR 检测方法比较 | 做实验 | ✅[E07](evidence.md#L45) 🟡[E08](evidence.md#L51) 🟡[E09](evidence.md#L57) | [C04](claims.md#L52) | [W-EXP-COMP](writing/04-experiments.md#L36) | [A-R1-3](writing/07-response.md#L47) — — |
| [R1-4](comments.md#L46) | 一致性、参数敏感性、复杂双曲线 | 做实验 + 解释 | ✅[E10](evidence.md#L63) ✅[E14](evidence.md#L87) 🟡[E19](evidence.md#L117) ✅[E25](evidence.md#L153) ✅[E26](evidence.md#L161) ❌[E27](evidence.md#L167) | [C01](claims.md#L9) | [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) | [A-R1-4](writing/07-response.md#L58) ❔ — |
| [R2-1](comments.md#L54) | 筛选排除了弱、不完整、畸变样本 | 做实验 | 🟡[E01](evidence.md#L9) 🟡[E11](evidence.md#L69) | [C08](claims.md#L94) [C10](claims.md#L133) | [W-EXP-DATA](writing/04-experiments.md#L3) [W-EXP-HARD](writing/04-experiments.md#L47) | [A-R2-1](writing/07-response.md#L86) — — |
| [R2-2](comments.md#L62) | 按可见度和杂波分层，给失败案例 | 做实验 | 🟡[E11](evidence.md#L69) ❌[E12](evidence.md#L75) | [C08](claims.md#L94) [C09](claims.md#L108) | [W-EXP-HARD](writing/04-experiments.md#L47) | [A-R2-2](writing/07-response.md#L97) — — |
| [R2-3](comments.md#L70) | 与几何感知方法的区别、完整检测器对比 | 解释 + 做实验 | ✅[E07](evidence.md#L45) 🟡[E08](evidence.md#L51) | [C04](claims.md#L52) [C11](claims.md#L143) [C13](claims.md#L164) | [W-INTRO-2](writing/01-intro.md#L14) [W-REL](writing/02-related.md#L3) [W-MET-2](writing/03-method.md#L16) [W-EXP-COMP](writing/04-experiments.md#L36) | [A-R2-3](writing/07-response.md#L108) — — |
| [R2-4](comments.md#L78) | 标注时间、一致性、同预算比较 | 部分接受：耗时、敏感性做；不做第二标注员 | ✅[E10](evidence.md#L63) ❌[E13](evidence.md#L81) ✅[E14](evidence.md#L87) ❌[E24](evidence.md#L147) ✅[E25](evidence.md#L153) ❌[E27](evidence.md#L167) | [C01](claims.md#L9) | [W-EXP-ANNOT](writing/04-experiments.md#L58) | [A-R2-4](writing/07-response.md#L119) — — |
| [R2-5](comments.md#L86) | 图像来源与评估独立性 | 解释 + 换划分 | 🟡[E01](evidence.md#L9) | [C03](claims.md#L38) [C10](claims.md#L133) | [W-EXP-DATA](writing/04-experiments.md#L3) | [A-R2-5](writing/07-response.md#L132) — — |
| [R2-6](comments.md#L94) | 固定测试集 + 递增训练集 | 做实验 | ✅[E04](evidence.md#L27) | [C03](claims.md#L38) [C10](claims.md#L133) | [W-EXP-DATA](writing/04-experiments.md#L3) [W-EXP-MAIN](writing/04-experiments.md#L14) | [A-R2-6](writing/07-response.md#L143) — — |
| [R2-7](comments.md#L102) | 区分重训练收益与可迁移性能 | 让步 + 做实验 | 🟡[E16](evidence.md#L99) ❌[E17](evidence.md#L105) | [C06](claims.md#L80) [C07](claims.md#L122) [C14](claims.md#L174) | [W-INTRO-3](writing/01-intro.md#L25) [W-EXP-D1](writing/04-experiments.md#L82) [W-DIS-TRANS](writing/05-discussion.md#L25) | [A-R2-7](writing/07-response.md#L154) — — |
| [R2-8](comments.md#L110) | 配对差异与置信区间 | 补统计 | 🟡[E15](evidence.md#L93) | [C03](claims.md#L38) [C05](claims.md#L66) [C06](claims.md#L80) | [W-EXP-MAIN](writing/04-experiments.md#L14) [W-EXP-D1](writing/04-experiments.md#L82) [W-CON](writing/06-conclusion.md#L3) | [A-R2-8](writing/07-response.md#L165) — — |
| [R2-9](comments.md#L118) | 中位数与均值混用 | 接受小修 | 🟡[E18](evidence.md#L111) | [C12](claims.md#L153) | [W-EXP-LAMBDA](writing/04-experiments.md#L71) | [A-R2-9](writing/07-response.md#L176) — — |
| [R2-10](comments.md#L126) | 弱 / 不完整反射缺少证据 | 做实验 + 限定措辞 | 🟡[E11](evidence.md#L69) | [C08](claims.md#L94) | [W-EXP-HARD](writing/04-experiments.md#L47) [W-DIS-LIMIT](writing/05-discussion.md#L14) [W-CON](writing/06-conclusion.md#L3) | [A-R2-10](writing/07-response.md#L187) — — |

## 3. 实验 → 服务于谁

| 实验 | 状态 | 内容 | 说法 | 意见 | 写作段落 |
|---|---|---|---|---|---|
| [E01](evidence.md#L9) | 🟡 | 数据来源与分组划分 | C10 | R2-1, R2-5 | [W-EXP-DATA](writing/04-experiments.md#L3) [A-R2-1](writing/07-response.md#L86) [A-R2-5](writing/07-response.md#L132) |
| [E02](evidence.md#L15) | ✅ | 主结果：band + fit | C02, C03, C11 | — | [W-ABS](writing/00-abstract.md#L3) [W-INTRO-3](writing/01-intro.md#L25) [W-MET-2](writing/03-method.md#L16) [W-EXP-MAIN](writing/04-experiments.md#L14) [W-CON](writing/06-conclusion.md#L3) |
| [E03](evidence.md#L21) | ✅ | 只看 attention fusion | C02 | R1-1 | [W-INTRO-2](writing/01-intro.md#L14) [W-EXP-SHAPE](writing/04-experiments.md#L25) [W-DIS-GAIN](writing/05-discussion.md#L3) [A-R1-1](writing/07-response.md#L25) |
| [E04](evidence.md#L27) | ✅ | 固定测试集 + 递增训练集 | C03, C05 | R2-6 | [W-ABS](writing/00-abstract.md#L3) [W-EXP-MAIN](writing/04-experiments.md#L14) [A-R2-6](writing/07-response.md#L143) |
| [E05](evidence.md#L33) | ✅ | 几何形状对照：box-mask | C02 | R1-1 | [W-INTRO-3](writing/01-intro.md#L25) [W-EXP-SHAPE](writing/04-experiments.md#L25) [W-DIS-GAIN](writing/05-discussion.md#L3) [A-R1-1](writing/07-response.md#L25) |
| [E06](evidence.md#L39) | ❌ | 其他形状对照（椭圆、平移带、只加辅助头） | C02 | R1-1 | [W-EXP-SHAPE](writing/04-experiments.md#L25) [A-R1-1](writing/07-response.md#L25) |
| [E07](evidence.md#L45) | ✅ | 通用注意力模块 | C04 | R1-3, R2-3 | [W-ABS](writing/00-abstract.md#L3) [W-EXP-COMP](writing/04-experiments.md#L36) [A-R1-3](writing/07-response.md#L47) [A-R2-3](writing/07-response.md#L108) |
| [E08](evidence.md#L51) | 🟡 | 完整检测器对比 | — | R1-3, R2-3 | [W-EXP-COMP](writing/04-experiments.md#L36) [A-R1-3](writing/07-response.md#L47) [A-R2-3](writing/07-response.md#L108) |
| [E09](evidence.md#L57) | 🟡 | band 监督插进 YOLOv8s | — | R1-3 | [W-EXP-COMP](writing/04-experiments.md#L36) [A-R1-3](writing/07-response.md#L47) |
| [E10](evidence.md#L63) | ✅ | 标注参数敏感性 | C01 | R1-2, R1-4, R2-4 | [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R1-2](writing/07-response.md#L36) [A-R1-4](writing/07-response.md#L58) [A-R2-4](writing/07-response.md#L119) |
| [E11](evidence.md#L69) | 🟡 | 困难样本分层 | C08 | R1-2, R2-1, R2-2, R2-10 | [W-EXP-HARD](writing/04-experiments.md#L47) [W-DIS-LIMIT](writing/05-discussion.md#L14) [W-CON](writing/06-conclusion.md#L3) [A-R1-2](writing/07-response.md#L36) [A-R2-1](writing/07-response.md#L86) [A-R2-2](writing/07-response.md#L97) [A-R2-10](writing/07-response.md#L187) |
| [E12](evidence.md#L75) | ❌ | 失败案例图、随机抽样示例 | C09 | R2-2 | [W-EXP-HARD](writing/04-experiments.md#L47) [A-R2-2](writing/07-response.md#L97) |
| [E13](evidence.md#L81) | ❌ | 标注时间与同预算比较 | C01 | R2-4 | [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R2-4](writing/07-response.md#L119) |
| [E14](evidence.md#L87) | ✅ | 同一标注员重复标注误差 | C01 | R1-4, R2-4 | [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R1-4](writing/07-response.md#L58) [A-R2-4](writing/07-response.md#L119) |
| [E15](evidence.md#L93) | 🟡 | 配对差异、置信区间、显著性 | C03, C05, C06 | R2-8 | [W-EXP-MAIN](writing/04-experiments.md#L14) [A-R2-8](writing/07-response.md#L165) |
| [E16](evidence.md#L99) | 🟡 | 数据集 1 复现 | C06, C07 | R1-2, R2-7 | [W-ABS](writing/00-abstract.md#L3) [W-INTRO-3](writing/01-intro.md#L25) [W-EXP-D1](writing/04-experiments.md#L82) [W-DIS-LIMIT](writing/05-discussion.md#L14) [W-DIS-TRANS](writing/05-discussion.md#L25) [A-R1-2](writing/07-response.md#L36) [A-R2-7](writing/07-response.md#L154) |
| [E17](evidence.md#L105) | ❌ | 跨数据集迁移：零样本 + 少样本 | C07, C14 | R2-7 | [W-EXP-D1](writing/04-experiments.md#L82) [W-DIS-TRANS](writing/05-discussion.md#L25) [A-R2-7](writing/07-response.md#L154) |
| [E18](evidence.md#L111) | 🟡 | λ 敏感性（新协议） | C12 | R2-9 | [W-EXP-LAMBDA](writing/04-experiments.md#L71) [A-R2-9](writing/07-response.md#L176) |
| [E19](evidence.md#L117) | 🟡 | 截断双曲线的参数估计 | — | R1-4 | [W-MET-1](writing/03-method.md#L3) [A-R1-4](writing/07-response.md#L58) |
| [E20](evidence.md#L123) | 🟡 | 让网络沿 band 取样读特征（exp6） | C02 | — | — |
| [E21](evidence.md#L129) | 🟡 | 以曲线为单位的检测器（exp0） | C02 | — | — |
| [E22](evidence.md#L135) | 🟡 | 信号编辑 benchmark 与反事实训练（exp5） | C02, C08 | — | — |
| [E23](evidence.md#L141) | ✅ | attention 与真实 band 的对齐 | C09 | — | — |
| [E24](evidence.md#L147) | ❌ | 半自动标注：计算机生成候选，人工校正选择 | C01 | R2-4 | [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R2-4](writing/07-response.md#L119) |
| [E25](evidence.md#L153) | ✅ | 与数据集官方标注的一致性 | C01 | R1-4, R2-4 | [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R1-4](writing/07-response.md#L58) [A-R2-4](writing/07-response.md#L119) |
| [E26](evidence.md#L161) | ✅ | 按官方框评估（结论是否依赖标框方式） | C01, C02 | R1-4 | [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R1-4](writing/07-response.md#L58) |
| [E27](evidence.md#L167) | ❌ | 现行规则下的同人重复标注 | C01 | R1-4, R2-4 | [W-MET-1](writing/03-method.md#L3) [W-EXP-ANNOT](writing/04-experiments.md#L58) [A-R1-4](writing/07-response.md#L58) |

## 4. 写作进度

| 段落 | 内容 | 思路 | 中文 | English |
|---|---|---|---|---|
| [W-ABS](writing/00-abstract.md#L3) | 摘要 | — | — | — |
| [W-INTRO-1](writing/01-intro.md#L3) | 背景与问题 | — | — | — |
| [W-INTRO-2](writing/01-intro.md#L14) | 现有方法的不足与本文思路 | — | — | — |
| [W-INTRO-3](writing/01-intro.md#L25) | 贡献列表 | — | — | — |
| [W-REL](writing/02-related.md#L3) | 与 GPR-Former、几何注意力的区别（含对比表） | — | — | — |
| [W-MET-1](writing/03-method.md#L3) | HBAT：参数、一致性保证、复杂双曲线 | ✅ | — | — |
| [W-MET-2](writing/03-method.md#L16) | 网络与推理（含 hyperbola fit） | — | — | — |
| [W-EXP-DATA](writing/04-experiments.md#L3) | 数据来源、划分、协议 | — | — | — |
| [W-EXP-MAIN](writing/04-experiments.md#L14) | 主结果与数据效率（新 Table II） | — | — | — |
| [W-EXP-SHAPE](writing/04-experiments.md#L25) | 消融：几何形状对照 | — | — | — |
| [W-EXP-COMP](writing/04-experiments.md#L36) | 对比：注意力模块与完整检测器 | — | — | — |
| [W-EXP-HARD](writing/04-experiments.md#L47) | 困难样本分层与失败案例 | — | — | — |
| [W-EXP-ANNOT](writing/04-experiments.md#L58) | 标注敏感性、耗时、一致性 | ✅ | — | — |
| [W-EXP-LAMBDA](writing/04-experiments.md#L71) | λ 敏感性 | — | — | — |
| [W-EXP-D1](writing/04-experiments.md#L82) | 数据集 1 复现与跨数据集迁移 | — | — | — |
| [W-DIS-GAIN](writing/05-discussion.md#L3) | 增益来源 | — | — | — |
| [W-DIS-LIMIT](writing/05-discussion.md#L14) | 适用条件与局限 | — | — | — |
| [W-DIS-TRANS](writing/05-discussion.md#L25) | 重训练收益与可迁移性 | — | — | — |
| [W-CON](writing/06-conclusion.md#L3) | 结论 | — | — | — |
| [A-EIC](writing/07-response.md#L3) | 回复 EIC | — | — | — |
| [A-AE](writing/07-response.md#L14) | 回复 AE | — | — | — |
| [A-R1-1](writing/07-response.md#L25) | 回复 R1-1 | — | — | — |
| [A-R1-2](writing/07-response.md#L36) | 回复 R1-2 | — | — | — |
| [A-R1-3](writing/07-response.md#L47) | 回复 R1-3 | — | — | — |
| [A-R1-4](writing/07-response.md#L58) | 回复 R1-4 | ✅ | ❔ | — |
| [A-R2-1](writing/07-response.md#L86) | 回复 R2-1 | — | — | — |
| [A-R2-2](writing/07-response.md#L97) | 回复 R2-2 | — | — | — |
| [A-R2-3](writing/07-response.md#L108) | 回复 R2-3 | — | — | — |
| [A-R2-4](writing/07-response.md#L119) | 回复 R2-4 | ✅ | — | — |
| [A-R2-5](writing/07-response.md#L132) | 回复 R2-5 | — | — | — |
| [A-R2-6](writing/07-response.md#L143) | 回复 R2-6 | — | — | — |
| [A-R2-7](writing/07-response.md#L154) | 回复 R2-7 | — | — | — |
| [A-R2-8](writing/07-response.md#L165) | 回复 R2-8 | — | — | — |
| [A-R2-9](writing/07-response.md#L176) | 回复 R2-9 | — | — | — |
| [A-R2-10](writing/07-response.md#L187) | 回复 R2-10 | — | — | — |
