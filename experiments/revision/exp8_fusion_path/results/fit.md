# 实验 8：加拟合定框之后（5 折合并，seed [0, 1, 2]；定框参数按这些 seed 的合并验证集选）

## 框中心做正样本（实验 1 原 baseline）

| 结构 | band + fit F1 | band + fit AP50 | box-mask + fit F1 | 对同结构无 attention（ΔF1） | 对原结构 band + fit（ΔF1） |
|---|---|---|---|---|---|
| 原结构 | 0.528 | 0.451 | 0.493 | +0.072 (3/0/0) | — |
| ① 融合挪到 bottleneck 前 | 0.513 | 0.433 | 0.491 | +0.056 (3/0/0) | -0.016 (1/0/2) |
| ② 融合后长条卷积 | 0.569 | 0.514 | 0.521 | +0.064 (3/0/0) | +0.041 (3/0/0) |
| ③ attention 头加 Non-local | 0.599 | 0.539 | 0.542 | +0.142 (3/0/0) | +0.070 (3/0/0) |

## 框反推顶点做正样本（实验 7 新 baseline）

| 结构 | band + fit F1 | band + fit AP50 | box-mask + fit F1 | 对同结构无 attention（ΔF1） | 对原结构 band + fit（ΔF1） |
|---|---|---|---|---|---|
| 原结构 | 0.591 | 0.542 | 0.502 | +0.018 (1/0/2) | — |
| ① 融合挪到 bottleneck 前 | 0.586 | 0.546 | 0.517 | +0.013 (3/0/0) | -0.005 (2/0/1) |
| ② 融合后长条卷积 | 0.620 | 0.566 | 0.532 | +0.023 (3/0/0) | +0.029 (3/0/0) |
| ③ attention 头加 Non-local | 0.554 | 0.483 | 0.553 | -0.019 (1/0/2) | -0.038 (0/0/3) |

## 验证集选中的定框参数

| 变体 | (t, s_seed, mode, NMS) | 验证 F1 |
|---|---|---|
| c_early_band_fitbox | [0.5, 0.1, 'blend', 0.5] | 0.570 |
| c_early_boxmask_fitbox | [0.6, 0.1, 'union', 0.5] | 0.520 |
| c_nlattn_band_fitbox | [0.5, 0.1, 'union', 0.5] | 0.581 |
| c_nlattn_boxmask_fitbox | [0.7, 0.5, 'blend', 0.5] | 0.551 |
| c_orig_band_fitbox | [0.4, 0.1, 'blend', 0.5] | 0.601 |
| c_orig_boxmask_fitbox | [0.5, 0.1, 'blend', 0.5] | 0.514 |
| c_strip_band_fitbox | [0.6, 0.1, 'union', 0.5] | 0.608 |
| c_strip_boxmask_fitbox | [0.3, 0.5, 'blend', 0.5] | 0.533 |
| t_early_band_fitbox | [0.7, 0.1, 'union', 0.5] | 0.605 |
| t_early_boxmask_fitbox | [0.6, 0.5, 'blend', 0.5] | 0.533 |
| t_nlattn_band_fitbox | [0.6, 0.1, 'blend', 0.5] | 0.617 |
| t_nlattn_boxmask_fitbox | [0.6, 0.5, 'blend', 0.5] | 0.534 |
| t_orig_band_fitbox | [0.6, 0.1, 'union', 0.5] | 0.579 |
| t_orig_boxmask_fitbox | [0.5, 0.5, 'blend', 0.5] | 0.521 |
| t_strip_band_fitbox | [0.5, 0.1, 'union', 0.5] | 0.586 |
| t_strip_boxmask_fitbox | [0.7, 0.1, 'union', 0.5] | 0.502 |
