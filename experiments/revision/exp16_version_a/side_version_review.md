# 旁路版：原理和审稿风险

> 2026-12-01，工作流 side-version-reviewer-panel：R1、R2、副编辑、版本 A 辩护方四个视角对照真实审稿意见（paper/revision/reviewer_comments_zh.md）、原稿（paper/manuscript/2main.tex）和实验 16 全部结果，综合成本备忘；关键数字已核对。

下文三个数依次是：数据集 1 新标注 pipe / 数据集 2 / 数据集 1 旧标注。

## 0. 旁路版的原理

- **结构**：检测通路是原来约 2M 参数的网络，在 bottleneck 上加一个通用空洞上下文块（ctxb）。共享主干上另挂论文原来的注意力头，用 HBAT band 监督（BCE + Dice，λ = 0.7）。这个头的输出**不进检测通路**，所以叫旁路。
- **推理**：检测器照常出框。fit 沿每个框附近的预测 band 拟合一条双曲线，再按曲线扩框、并框。
- **为什么有效**：band 损失本身不改变检测器。ctxb → 旁路 band 网络输出是 −0.007 / +0.008 / −0.003，都不显著；推理时换成均匀图或真值图，450/450 个 run 的预测逐字节不变。收益全部在解码这一步：
  - band 是一条细弧，阈值化后能看出顶点和两翼，fit 才能定出框的位置和宽度。
  - box-mask 是实心矩形，fit 在上面找不到曲线。
  - 同网络、同 fit，band 比 box-mask 高 +0.050 / +0.104 / +0.018。
  - fit 主要提高的是 precision。
- **和原稿的关系**：原稿的 concat 在推理时本来就不读这张图。数据集 2 上换成均匀图，F1 从 0.468 变成 0.464，差 −0.003 [−0.008, +0.001]。所以原网络实际上已经在按旁路方式工作；旁路版只是把这一点写成明确的设计，再加一个通用上下文块。

## 1. 结论

审稿人会有意见，但大部分能用现有证据回答，或者几小时内补上。最大的风险有两个：
- **编辑把它当新稿**：标题、机制、结构、数字全变了。
- **R2-3 质疑新颖性**："检测器 + 事后拟合"正是原稿 Section II 第 217 行批评的路线，而且预训练的完整检测器分数更高。

**和版本 A 比**：只要版本 A 还叫 attention，旁路版的风险明显更小。如果版本 A 也诚实改口，两者风险接近。目前版本 A 的优势是已经做过预先登记复现；旁路版的新 seed 复现通过后，旁路版更稳。

| 角色 | 对旁路版 | 对版本 A |
|---|---|---|
| R1 | 可以接受，但要按重新定位的论文写；条件齐了可能转小修。复现失败，或"检测器 + 图像域拟合"基线打平，就以新颖性不足拒稿 | 保留"注意力改善特征"的说法，就等于 R1-1 没回答 |
| R2 | 不会因此原则上拒稿；按现有证据，大概率再一轮大修 | 保留 attention 标题就拒（自相矛盾） |
| AE | 可按大修处理，前提是：明确申请改标题、每张主表保留原方法、复现通过。真正的风险是 28 天不够 | 三个选项里最难接受。AE 自己最偏向"原网络 + fit"当主方法，旁路版作稳健性结果 |
| 版本 A 辩护方 | 复现通过并改标题后，比版本 A 更干净 | 改口后风险略小，因为复现和各项分析都已做完 |

## 2. 旁路版能更好回答的意见

1. **R1-1，以及 AE 的关键问题"几何先验和多加一个像素任务分不开"**：旁路版拆得最干净。
   - 像素任务对网络没有作用：−0.007 / +0.008 / −0.003。
   - 收益只在解码：fit 增益 +0.029 / +0.075 / +0.029，都显著。
   - 同网络、同 fit，band 胜过 box-mask，三个设置都显著。其中包括版本 A 预先登记没过的数据集 1 旧标注：版本 A 是 −0.006 [−0.031, +0.020]，旁路版是 +0.018 [+0.006, +0.031]。但旁路版这个结果是事后得到的。
2. **内部一致**：版本 A 的读图器被自己的对照否定了。
   - 同一支路直接读特征（ctxf）一样好：−0.008 / +0.008 / +0.005。
   - ctxb 在两个设置上更好：−0.026 / −0.024。
   - 不监督的图和 band 一样：+0.005 / +0.004 / +0.016。
   
   旁路版没有哪一部分的说法被自己的对照否定。
3. **R1-3、R2-3 和原 Table III**：旁路版不再和 SE、CBAM、Non-local 比谁的注意力更好。v1 上 band 融合输给 Non-local −0.034，0/10。旁路版是叠在通用上下文块之上的：ctxb → 旁路版 +0.022 / +0.083 / +0.026。
4. **对论文原方法**：三个设置都显著，+0.032 / +0.047 / +0.045。
5. **措辞对得上**：R1 原话就把这个方法叫 "auxiliary supervision mechanism"。

**不如版本 A 的地方**：
- box-mask 用它自己在验证集上选中的解码时，旁路版在数据集 1 新标注上只领先 +0.010 [−0.008, +0.027]；版本 A 在这里是 +0.049，显著。
- 分层、官方框、参数精度这几项分析，旁路版一项都还没做。

## 3. 预计的意见（按严重度排序）

| 严重度 | 谁 / 编号 | 对方会怎么说 | 现有证据怎么答 | 还缺什么（成本） | 范围 |
|---|---|---|---|---|---|
| 可能致命 | 编辑、AE | 标题、机制、结构、数字全变了，这是新稿 | 原 concat 推理时不读图（−0.003）；band 头不加 fit 对无注意力 −0.002 / +0.014 / +0.007，都不显著；HBAT、band、注意力头、损失、λ 都没变；改动是回答 R1-1 的直接结果 | 写"主要改动总结"；每张主表保留原方法（加 fit 和不加 fit 各一行）；现在就申请延期 | 两版都有，旁路版更突出 |
| 可能致命 | R2-3、R1-3、AE | 这就是 Section II 批评的"检测器 + 事后拟合"；预训练检测器更强 | 新意只能放在监督目标上：同网络同 fit，band 对 box-mask +0.050 / +0.104 / +0.018，对不监督图（读图器上）+0.049 / +0.081 / +0.037。检测器对比只有 v1、数据集 2 的结果：0.585 高于从零训练的 YOLOv8s（0.452），低于预训练 YOLOv8s（0.599 / 0.697）和 Faster R-CNN（0.724）；预训练 YOLOv8s 上加 fit 反而降 0.029 | 图像域拟合基线（第 5 节第 3 项）；v2 检测器表（200–300 run，2–3 h）；Discussion 写明只对从零训练的小模型有效 | 两版都有，旁路版更尖锐 |
| 可能致命 | R2-1、AE | 弱、残缺、畸变目标是论文动机，证据在哪 | 旁路版还没有分层结果。版本 A：数据集 2 截断目标召回从 0.407 升到 0.616（来自 fit）；手工 band 在截断目标上没有优势；v1 弱目标 +0.069，不显著（n = 29） | 旁路版分层（几分钟）；随机抽样的失败案例（半天）；弱目标仍不显著，就改引言的动机 | 两版 |
| 主要 | R1、R2、AE、版本 A 辩护方 | ctxb 是看过同一批 seed、同一批测试折的结果后才选的；先后试了 20 多种结构；新 seed 不等于新数据 | 版本 A − 旁路版只有 −0.009 / −0.007 / −0.003。band 胜过 box-mask（同 fit）在三种检测通路上都成立：concat +0.071 / +0.079 / +0.023；读图器 +0.052 / +0.112 / −0.006；旁路 +0.050 / +0.104 / +0.018 | 预先登记复现（第 5 节第 1 项）；补充材料列出所有试过的变体；图像 × seed 双向 bootstrap（写脚本 2–3 h）；承认没有从未用过的测试集 | 旁路版 |
| 主要 | R1-1、R2、AE | 起作用的是双曲线，还是任何细曲线都行？fit 是为曲线写的，对 box-mask 不公平 | box-mask 用自己选中的解码：+0.010（不显著）/ +0.063 / +0.030；不含双曲线模型的 Voronoi 解码和 fit 差不多：+0.009 / −0.002 / +0.010 | 平移 band、等面积椭圆两组对照（约 300 run，不到 1 h） | 两版 |
| 主要 | R1、R2、AE | 提升主要来自通用上下文块 | 无注意力 → ctxb：+0.097 / +0.068 / +0.104。band 自己的贡献，ctxb → 旁路版：+0.022 [−0.000, +0.043] / +0.083 / +0.026。数据集 1 新标注全部类别：−0.007 | 不用跑；主表加一行 ctxb，写明数据集 1 新标注不显著 | 两版 |
| 主要 | R1-4、R2-4、AE | 伪 band 和手工 band 一样，HBAT 对检测没用 | 旁路版手工 band − 伪 band：+0.009 / +0.018 / −0.010，都不显著。伪 band 是从 HBAT 的紧框推出来的。只有原 concat 上手工 band 显著更好（数据集 1 新 +0.019，旧 +0.036） | 用官方框推伪 band（数据集 2，约 50 run）；旁路版参数精度（约 30 min）；HBAT 的贡献改写为"标注双曲线参数" | 两版 |
| 主要 | R1-2、R2-10、AE | rebar 和全部类别上 fit 降分；你们自己的验证集在数据集 1 上不会选 fit | 旁路版数据集 1 新标注全部类别：fit 增益 −0.010 [−0.017, −0.003]；验证 F1 网络 0.312 高于 fit 0.296；数据集 2 验证集选的是 Voronoi（0.619 对 0.614）。fit 是方法定义里事先定死的 | fit 开关规则：拟合残差大时退回网络框（后处理，半天）；或者限定适用范围，并把全部类别结果放进主表 | 两版 |
| 主要 | R1-4、R2、AE | 真值框和 fit 扩框用的是同一个公式 | 旁路版还没测。版本 A：数据集 2 官方框下差距变大（+0.040 → +0.101）；数据集 1 新标注官方框下 fit 增益消失（+0.005） | 第 5 节第 2 项 | 两版 |
| 主要 | AE、R2-6、R2-7 | v1 的表（数据效率、Table III、λ、标注敏感性、迁移）要用新方法在 v2 上重做 | 这些表都只有 v1、原方法的结果 | 约 2000 run，两台约 5 h；写作时间更紧 | 两版 |
| 主要 | R1、R2 | 标题、Fig. 3、Grad-CAM（Figs. 4–5）、λ 研究描述的东西已经不存在了 | 450/450 个 run 预测逐字节不变 | 重写约 2–3 天；Grad-CAM 换成随机抽样的"预测 band + 拟合曲线"图（含失败案例）；λ 研究重做（约 1 h）或删掉 | 旁路版 |
| 次要 | R1、R2、AE | fit 的耗时和灵敏度要报告；不能再说"没有额外推理开销"；原稿"减少漏检"的说法要改；band 头不影响检测器，为什么还要一起训练 | fit 约 10 ms / 检测；部分 fit 参数落在网格边上；旁路版对原方法在数据集 1 新标注上 ΔP +0.090、ΔR −0.009 | 计时几分钟；灵敏度表 1–2 h；改写相应段落 | 两版 |

## 4. 如果写旁路版，怎么写

**标题**（AE 的建议，保留 "Hyperbola-Band … Supervision"）：
*Hyperbola-Band Supervision and Geometric Decoding for Target Detection in GPR B-Scan Images*
（基于双曲线带监督与几何解码的 GPR B-scan 目标检测）

**贡献 2 改写**：
> A hyperbola-band auxiliary output is trained together with a lightweight detector and decoded at inference by fitting a hyperbola along the predicted band of each detection. The shape of the band, not the added pixel-level task, is what makes this decoding work.

（和轻量检测器一起训练一个双曲线带辅助输出，推理时沿每个检测的预测 band 拟合双曲线来解码。起作用的是 band 的形状，不是多出来的像素级任务。）

**回复信里"为什么改方法"**：
> To answer Comment R1-1, we tested whether the detector actually uses the band-supervised attention map. It does not: replacing the map with a uniform map at inference changed F1 on Dataset 2 by −0.003 [−0.008, +0.001], and the band head without decoding gave no significant gain in any of the three settings.

（为回答 R1-1，我们检验了检测器是否真的用到这张图。结论是没有：推理时换成均匀图，F1 只变 −0.003；不加解码时，band 头在三个设置上都没有显著提升。）

> The benefit appears only when the band-shaped output is decoded geometrically: with the same network and decoder, band supervision outperforms filled-box supervision by +0.050, +0.104 and +0.018 F1, all with 95% confidence intervals above zero.

（收益只在对 band 形状的输出做几何解码时才出现：同网络、同解码，band 比实心框监督高 +0.050 / +0.104 / +0.018，置信区间都在 0 以上。）

> We therefore describe the method as what it is, an auxiliary hyperbola-band output decoded by hyperbola fitting, and request a corresponding change of title. The submitted configuration remains a row in every main table, and because the detection backbone was chosen during exploratory experiments, we confirmed the main comparisons on unused random seeds with decision rules fixed in advance.

（所以我们按实际机制描述方法，并请求相应修改标题；原稿配置在每张主表保留一行；检测骨架是探索中选出的，主比较已在未用过的 seed 上按事先定好的规则复现。）

最后一句要等复现通过才能写；第二句的数字届时换成复现结果。另外要说明"三个设置"其实来自两个数据集。

## 5. 写之前必须补的实验

| 优先级 | 内容 | 判断规则 / 目的 | 成本 |
|---|---|---|---|
| 1 | 新 seed 预先登记复现：数据集 2 和数据集 1 旧标注用 seed 20–29，数据集 1 新标注用 seed 10–19 | 开跑前写好规则：旁路版 − 原方法 + fit 的 CI > 0；旁路 band + fit − 旁路 box-mask 的 CI > 0（box-mask 用同一个 fit 和它自己的最佳解码各比一次）。不过就不采用旁路版 | 旁路 band、旁路 box-mask、原方法三组共 450 run，约 1 h；再加版本 A 和 ctxb 是 300 run，约 40 min |
| 2 | 旁路版的推理分析（不用训练） | 官方框评测（IoU 0.3 / 0.5 / 0.7）加放大框尺度对照；顶点 / slope 精度；截断分层；双向 bootstrap；fit 计时 | 机器 1–2 h，改脚本 2–3 h |
| 3 | 图像域拟合基线：同一检测器，不要 band 头，在检测框内对图像或边缘拟合双曲线，用同样的扩框规则 | 回答 R2-3：和 Sun、Zhu、Lei 那类"检测 + 拟合"方法有什么区别 | 只用 CPU，实现 0.5–1 天，跑几分钟 |

时间够的话，下一步做平移 band 和等面积椭圆两组对照（约 300 run，不到 1 h）。不管选哪个版本，都应该现在就发延期申请。

**核对**：所有引用的数字都对照原文件核对过。只有一处 AE 写错了：原方法对 box-mask（各自最佳解码）在数据集 1 新标注上的 +0.076 是 AP50，F1 实际是 +0.083 [+0.063, +0.105]。

所用结果文件：
- /home/yang/github/shuangquxian/experiments/revision/exp16_version_a/results/bh16.md
- /home/yang/github/shuangquxian/experiments/revision/exp16_version_a/results/a.md
- /home/yang/github/shuangquxian/experiments/revision/exp16_version_a/results/ablation.md（数字取自 /home/yang/github/shuangquxian/experiments/revision/exp16_version_a/README.md 的消融一节）
- /home/yang/github/shuangquxian/experiments/revision/exp16_version_a/results/ctx16.md
- /home/yang/github/shuangquxian/experiments/revision/exp16_version_a/results/dec16.md
- /home/yang/github/shuangquxian/experiments/revision/exp15_band_attention/README.md
- /home/yang/github/shuangquxian/experiments/revision/README.md
- /home/yang/github/shuangquxian/experiments/revision/exp3_comparison/detectors/README.md