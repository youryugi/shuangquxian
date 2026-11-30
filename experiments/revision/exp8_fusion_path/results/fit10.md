# 实验 8：加拟合定框之后（5 折合并，seed [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]；定框参数按这些 seed 的合并验证集选）

## 框中心做正样本（实验 1 原 baseline）

| 结构 | band + fit F1 | band + fit AP50 | box-mask + fit F1 | 对同结构无 attention（ΔF1） | 对原结构 band + fit（ΔF1） |
|---|---|---|---|---|---|
| 原结构 | 0.585 | 0.541 | 0.499 | +0.112 (10/0/0) | — |
| ① 融合挪到 bottleneck 前 | 0.529 | 0.455 | 0.502 | +0.057 (9/0/1) | -0.056 (1/0/9) |
| ③ attention 头加 Non-local | 0.599 | 0.543 | 0.533 | +0.127 (10/0/0) | +0.014 (8/0/2) |

## 验证集选中的定框参数

| 变体 | (t, s_seed, mode, NMS) | 验证 F1 |
|---|---|---|
| c_early_band_fitbox | [0.3, 0.1, 'blend', 0.5] | 0.566 |
| c_early_boxmask_fitbox | [0.6, 0.1, 'blend', 0.5] | 0.490 |
| c_nlattn_band_fitbox | [0.5, 0.1, 'union', 0.5] | 0.572 |
| c_nlattn_boxmask_fitbox | [0.6, 0.1, 'blend', 0.5] | 0.525 |
| c_orig_band_fitbox | [0.7, 0.1, 'union', 0.5] | 0.587 |
| c_orig_boxmask_fitbox | [0.6, 0.5, 'blend', 0.5] | 0.505 |
