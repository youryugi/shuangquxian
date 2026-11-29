## 1+2. pooled test F1 复现 / oracle F1
| exp | test F1 (复现) | r1.json | oracle F1 | val 阈值 | oracle 阈值 |
| curve_local | 0.526 | 0.526 | 0.538 | 0.24 | 0.25 |
| curve_hough | 0.520 | 0.520 | 0.548 | 0.20 | 0.20 |
| curve_boxgrid | 0.509 | 0.509 | 0.518 | 0.18 | 0.17 |
| curve_hough_boxpseudo | 0.489 | 0.489 | 0.514 | 0.17 | 0.17 |
| hbatbox_flipfix_none | 0.472 | 0.472 | 0.499 | 0.58 | 0.55 |
| hbatbox_flipfix_abs_fitbox | 0.585 | 0.585 | 0.601 | 0.54 | 0.64 |
| hbatbox_flipfix_boxmask_bandbox_nms | 0.541 | 0.541 | 0.554 | 0.50 | 0.55 |

| A → B | Δ val-thr F1 | Δ oracle F1 |
| curve_local → curve_hough | -0.006 [-0.029, +0.018] 4/0/6 | +0.010 [-0.005, +0.027] 7/0/3 |
| curve_boxgrid → curve_hough | +0.011 [-0.010, +0.031] 6/0/4 | +0.030 [+0.013, +0.049] 9/0/1 |
| curve_hough_boxpseudo → curve_hough | +0.030 [+0.004, +0.057] 7/0/3 | +0.034 [+0.012, +0.058] 8/1/1 |
| hbatbox_flipfix_none → curve_local | +0.053 [+0.033, +0.074] 9/0/1 | +0.039 [+0.019, +0.059] 8/0/2 |
| hbatbox_flipfix_boxmask_bandbox_nms → curve_hough | -0.022 [-0.042, -0.001] 2/0/8 | -0.006 [-0.027, +0.015] 5/0/5 |
| hbatbox_flipfix_boxmask_bandbox_nms → curve_local | -0.015 [-0.035, +0.004] 3/0/7 | -0.016 [-0.034, +0.003] 3/0/7 |
| hbatbox_flipfix_abs_fitbox → curve_hough | -0.065 [-0.084, -0.045] 0/0/10 | -0.053 [-0.066, -0.037] 1/0/9 |

## 3. 曲线误差：只在 A、B 都命中的 GT 上（每 seed 取中位数，再对 seed 平均）
curve_local → curve_hough: n 共同命中≈84; 顶点 2.65 → 2.75 px (+0.096 [+0.002, +0.188] 7/0/3); slope 0.109 → 0.072 (-0.038 [-0.045, -0.029] 0/0/10)
curve_boxgrid → curve_hough: n 共同命中≈78; 顶点 2.71 → 2.74 px (+0.035 [-0.133, +0.187] 6/0/4); slope 0.127 → 0.074 (-0.053 [-0.061, -0.045] 0/0/10)
curve_hough_boxpseudo → curve_hough: n 共同命中≈78; 顶点 3.26 → 2.79 px (-0.473 [-0.749, -0.215] 1/0/9); slope 0.089 → 0.074 (-0.015 [-0.023, -0.006] 1/0/9)

## 4. slope |log 比| 的参照
训练集 slope 中位数 2.90; 用它当常数预测，测试集 |log 比| 中位数 = 0.168
同图 GT 平均 log slope 当预测（oracle，只算≥2 目标的图，n=143）：中位数 0.099
测试集 slope 分位数 10/50/90: [1.99 2.99 4.08]
