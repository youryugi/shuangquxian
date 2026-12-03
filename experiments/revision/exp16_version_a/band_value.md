# band 还能不能说有用：结论备忘

> 2026-12-01，工作流 band-value-audit（4 个读者扫全部实验记录 → 辩护 → 三个质疑视角 → 综合）的结论；关键数字已对照 exp12 v2.md、exp16 ablation.md、fit_chosen_*.json、exp6 README 核过。

## 一、直接回答

能说，但只能说成一件事：**band 监督让注意力图长成双曲线形状，fit 才能把它解成更准的框。** 不能说 band 让网络特征变好。也还不能说"必须手工标 band"，因为"用框自动生成伪 band 再做同样的 fit"这个对照从来没跑过。

下文数字除特别标注外，都来自 split v2（无泄漏）。三个数依次是数据集 1 新标注 pipe / 数据集 2 / 数据集 1 旧标注。

## 二、站得住的说法（v2）

| 说法 | 证据（ΔF1 [95% CI]，胜/负） | 文件 |
|---|---|---|
| 同一个读图器、同一个 fit：band 比不监督好，三个设置都显著 | +0.049 [+0.027, +0.076] 10/0；+0.081 [+0.056, +0.109] 10/0；+0.037 [+0.020, +0.054] 9/1 | exp16_version_a/results/ablation.md |
| fit 的增益依赖 band（交互项：band 图上的 fit 增益减去不监督图上的） | +0.044 [+0.017, +0.072]；+0.078 [+0.046, +0.114]；+0.021 [+0.003, +0.037] | 同上 |
| 同一个 fit 下 band 比 box-mask 好（数据集 2、数据集 1 新标注 pipe） | 读图器：+0.052 [+0.030, +0.078] 9/1；+0.112 [+0.094, +0.128] 10/0<br>原 concat：+0.071 [+0.047, +0.095] 10/0；+0.079 [+0.059, +0.097] 10/0 | 同上 |
| 让 box-mask 用它自己的解码器（Voronoi + NMS），原 concat 上 band 仍然领先 | 数据集 2：+0.063 [+0.045, +0.080] 10/0<br>数据集 1 新 pipe：+0.076 [+0.054, +0.102] 10/0 | exp12_split_v2/results/v2.md |
| 作为让步要写明：不加 fit 时 band、box-mask、不监督分不出差别 | 读图器，不监督 → band：+0.005 / +0.004 / +0.016，CI 都含 0 | ablation.md |

## 三、要删掉或改弱的说法

1. **"band 让注意力或特征更好"**：v2 网络层面没有一项显著。
2. **"版本 A 比原方法多出的收益来自 band"**：这部分来自读图器，而读图器换成不监督或 box-mask 也一样有效。
3. **"band 在所有设置上都胜过 box-mask"**：
   - 数据集 1 旧标注的预注册检验失败：−0.006 [−0.031, +0.020]。20 个 seed 合并是 +0.023 [−0.000, +0.046]。
   - 辩方 §2b 列了 5 个旧标注比较，说"3 个显著"，实际按 CI 只有 2 个。
4. **"band 比框监督高 0.05–0.11"**：这个数是把 fit 硬套在 box-mask 图上得到的。另外，辩方说 exp16 没有"读图器 box-mask + Voronoi"这一组，这是错的，fit_chosen_*.json 里有这组结果：
   - 数据集 2 测试集：0.497，版本 A 是 0.607。
   - 数据集 1 旧标注测试集：0.585，版本 A 是 0.601。验证集上反而是它略高：0.613 对版本 A 的 0.611。
   - 这两组都还没有配对 CI。
5. **rebar**：主方法 0.033，无注意力 0.081，差 −0.048 [−0.069, −0.028]。论文要把适用范围限定在双曲线状的回波。
6. **只有 v1（有泄漏）结果的说法**：数据效率、标注鲁棒性、强检测器、参数精度、官方框评估。只能定性引用并标明 v1，或者重跑。
7. **标注成本低**：从来没有计过时（board E13 状态是"未做"）。
8. **框的冗余数字写法要改**：原文写的是"±3%"，应改为"未截断的 151 个目标，由框反推 slope 的中位误差 ×1.03，96% 在 ±15% 内"（exp3_comparison/yolo_band/runs_cv/band_value/summary.md §2，v1）。

## 四、论文和回复信里怎么写

1. "Without the hyperbola-fitting decoder, band-supervised, box-mask-supervised and unsupervised attention yield statistically indistinguishable detection accuracy; the value of the band annotation lies in making the predicted map decodable as a hyperbola."
   - 意思：不加 fit 时三种监督没有差别；band 的价值在于让预测图能按双曲线解码。
2. "With the same network and decoder, band supervision outperforms an unsupervised attention head in all three settings (+0.037 to +0.081 F1, 95% CIs above zero) and a filled-box mask on Dataset 2 and on the pipe class of Dataset 1 (+0.112 and +0.052); on Dataset 1 with the original annotation the box-mask control also benefits from fitting and the difference is not significant (−0.006, 95% CI [−0.031, 0.020])."
   - 意思：网络和解码器都相同时，band 在三个设置上都胜过不监督，在两个设置上胜过 box-mask；旧标注上两者没有显著差别，这一点主动交代。
3. "The map reader accounts for the improvement over the originally submitted fusion and is equally effective with box-mask or unsupervised maps."
   - 意思：比原方法多出的提升来自读图器，和用哪种监督无关。
4. "For blob-like rebar reflections, hyperbola fitting lowers F1, so the benefit is limited to targets with hyperbolic reflections."
   - 意思：rebar 上 fit 会掉点，适用范围限于双曲线回波。

回复信的分工：R1-1 用第 1、2 句回答。R2-4 只能二选一：先做计时（一个人约 30 张图，HBAT 和画框交替顺序），或者把成本明确写成局限，不要声称成本低。

## 五、审稿人最可能抓住的漏洞

**没有"由框自动生成的伪 band + 同一个 fit"对照。**

- HBAT 框本身就是 band 的外接矩形。
- 未截断目标由框反推 slope，中位误差只有 ×1.03（v1）。
- 厚度统一成一个值也不掉点：−0.002（v1）。
- fit 的出框规则和 HBAT 派生 GT 框用的是同一个公式（见 exp15 README 的 pbst 核查）。

所以审稿人可以说：你们证明的是"双曲线形状的监督 + 双曲线解码"有用，不是"手工标 band"有用。

## 六、补实验（按优先级）

1. **伪 band + fit**
   - 做法：用 exp6/exp7 的 box_curve 弧，厚度 16 px，当作注意力监督；读图器和原 concat 各跑一遍，三个设置都跑，seed 与 exp16 配对；按截断 / 未截断 / 单翼分层报告。
   - 成本：约 300 次训练，约 15 分钟，再加 fit 约 15 分钟。
   - 支持 band 的结果：手工 band + fit 胜过伪 band + fit，CI > 0，而且差距集中在截断和单翼目标上（v1 时约占目标的 30%）。
   - 削弱 band 的结果：差距小于约 0.01 且 CI 含 0。那么就检测 F1 而言不需要手工 band，论文只能退到"双曲线形状的监督"这个说法。
2. **只做后处理，约 15 分钟**
   - (a) 给读图器 box-mask + Voronoi 补配对 CI，并加一行"每个 arm 用验证集选出的解码器"。
   - (b) 数据集 2 改用官方框评分，并按 IoU 0.3 / 0.5 / 0.7 拆开。
   - 支持：数据集 2 上版本 A 对 box-mask 最佳解码器、在官方框评分下仍然 CI > 0。
   - 削弱：官方框上差距消失，说明优势来自 GT 和解码器共用同一种几何。
   - 另外，统计审查方在内存里同时重抽测试图和 seed，算出数据集 1 的下界接近 0。这个结果没有落到文件里，可以在这一步一并复核。
3. **参数精度，只做推理，约 15 分钟**
   - 做法：在 exp16 的 v2 模型上，用 fit 得到的顶点和 slope 对比 HBAT 标签；对照框几何、box-mask + fit，以及第 1 项做完后的伪 band + fit；按截断 / 未截断分层。
   - 支持：截断目标上 band + fit 明显优于框几何（v1 的 YOLO 结果是 ×1.09 对 ×1.24）。这是框给不了的输出。
   - 削弱：在论文的轻量模型上没有差别。