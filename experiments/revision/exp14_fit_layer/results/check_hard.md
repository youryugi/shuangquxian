# 检查 2：GPU 硬 fit 与 fit_hyperbola.fit_seed

数据：v1 的 hbatbox_aug_abs，fold 0，seed [0, 1, 2]，val + test，band 阈值 0.5 / 0.7（同一张图的两个阈值叠成一批），分数 ≥ 0.1 的检测作种子。

- 种子数 1588；fit_seed 返回 None 472 个，GPU 版 472 个
- 结果不一致（任一字段差 > 1e-4 或一边是 None）：**0 个（0.00%）**；一致的种子里最大字段差 0.00e+00
- 用时：fit_seed 40.3 ms / 个，GPU 批量版 4.1 ms / 个（同时有两个训练进程在用这块卡）
