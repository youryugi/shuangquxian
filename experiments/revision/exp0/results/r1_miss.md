curve_local                              命中 0.490 | 有候选但分数低 0.209 | 只有 IoU0.3–0.5 0.250 | 完全没有 0.051 | 阈值0 recall上限 0.699 | 每图预测数 29
curve_hough                              命中 0.497 | 有候选但分数低 0.211 | 只有 IoU0.3–0.5 0.241 | 完全没有 0.050 | 阈值0 recall上限 0.709 | 每图预测数 29
curve_hough_boxpseudo                    命中 0.468 | 有候选但分数低 0.219 | 只有 IoU0.3–0.5 0.263 | 完全没有 0.050 | 阈值0 recall上限 0.686 | 每图预测数 29
hbatbox_flipfix_none                     命中 0.451 | 有候选但分数低 0.231 | 只有 IoU0.3–0.5 0.277 | 完全没有 0.041 | 阈值0 recall上限 0.682 | 每图预测数 48
hbatbox_flipfix_abs_fitbox               命中 0.541 | 有候选但分数低 0.180 | 只有 IoU0.3–0.5 0.235 | 完全没有 0.044 | 阈值0 recall上限 0.721 | 每图预测数 38
hbatbox_flipfix_boxmask_bandbox_nms      命中 0.524 | 有候选但分数低 0.196 | 只有 IoU0.3–0.5 0.245 | 完全没有 0.034 | 阈值0 recall上限 0.721 | 每图预测数 39

## 分层：阈值0 recall 上限（IoU≥0.5）与 val 阈值 recall
vis=clear   | curve_local 0.61/0.77 | curve_hough 0.60/0.76 | curve_hough_bo 0.57/0.74 | none 0.57/0.73 | abs_fitbox 0.65/0.78 | boxmask_bandbo 0.64/0.77 (n=115)
vis=medium  | curve_local 0.44/0.63 | curve_hough 0.45/0.66 | curve_hough_bo 0.41/0.63 | none 0.41/0.62 | abs_fitbox 0.53/0.66 | boxmask_bandbo 0.49/0.67 (n=74)
vis=weak    | curve_local 0.24/0.63 | curve_hough 0.25/0.65 | curve_hough_bo 0.28/0.67 | none 0.14/0.68 | abs_fitbox 0.21/0.69 | boxmask_bandbo 0.22/0.70 (n=27)
comp=both    | curve_local 0.47/0.67 | curve_hough 0.48/0.69 | curve_hough_bo 0.47/0.68 | none 0.50/0.70 | abs_fitbox 0.58/0.73 | boxmask_bandbo 0.55/0.72 (n=164)
comp=single  | curve_local 0.62/0.86 | curve_hough 0.61/0.83 | curve_hough_bo 0.52/0.75 | none 0.37/0.67 | abs_fitbox 0.51/0.76 | boxmask_bandbo 0.50/0.78 (n=49)

## 曲线 arm：'顶点找到了'（最近预测顶点 ≤ 10 px，不看阈值）但框 IoU < 0.5 的比例
curve_local: 顶点 ≤10px 的 GT 0.882；其中框没匹配上 0.232
curve_hough: 顶点 ≤10px 的 GT 0.870；其中框没匹配上 0.213
curve_hough_boxpseudo: 顶点 ≤10px 的 GT 0.834；其中框没匹配上 0.217

## decode 结构上限：测试 GT 顶点落进同一 / 相邻 8px 格子（3×3 峰值抑制）
GT 222；有别的 GT 顶点在相邻格子内(≤1格) 0，≤2格 2；同图最近顶点距离 px 分位数 10/25/50: [28.3 32.5 53.6]
curve_local                    TP 109  FP 83: 背景 0.30 | 重复(目标已命中) 0.13 | 未命中目标但框不准 IoU0.3-0.5 0.41 | 未命中目标 IoU0.1-0.3 0.16
curve_hough                    TP 110  FP 94: 背景 0.35 | 重复(目标已命中) 0.13 | 未命中目标但框不准 IoU0.3-0.5 0.37 | 未命中目标 IoU0.1-0.3 0.15
hbatbox_flipfix_none           TP 100  FP 100: 背景 0.17 | 重复(目标已命中) 0.25 | 未命中目标但框不准 IoU0.3-0.5 0.36 | 未命中目标 IoU0.1-0.3 0.22
hbatbox_flipfix_abs_fitbox     TP 120  FP 69: 背景 0.26 | 重复(目标已命中) 0.27 | 未命中目标但框不准 IoU0.3-0.5 0.35 | 未命中目标 IoU0.1-0.3 0.12
