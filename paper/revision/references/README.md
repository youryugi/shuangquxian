# 参考文献 PDF（2026-11-30 下载）

都来自 arXiv 或出版社的开放获取页面。文件名开头的编号就是下面的分组。目前都没有被论文引用（GPR-Former 除外，而它不能公开下载）。

## 1. 用掩码监督注意力，再融合进检测器（论文现方法的同类）

| 文件 | 论文 | 和我们的关系 |
|---|---|---|
| 1-1_MGAN | Pang et al., Mask-Guided Attention Network for Occluded Pedestrian Detection, ICCV 2019 | 用可见区域的掩码监督注意力，再乘到特征上。报告粗掩码和精细掩码效果相近。我们第 10 轮的 gate 融合和 concat 没有区别 |
| 1-2_SDS-RCNN | Brazil et al., Illuminating Pedestrians via Simultaneous Detection & Segmentation, ICCV 2017 | 用框生成的弱分割监督共享层。本质上就是我们的 box-mask 对照 |
| 1-3_GAIN | Li et al., Tell Me Where to Look: Guided Attention Inference Network, CVPR 2018 | 可训练的注意力；扩展版用像素掩码监督。抹掉被关注区域后要求分数下降（我们的实验 5 counterfactual 是同类） |
| 1-4_ABN-human-attention | Mitsuhara et al., Embedding Human Knowledge into Deep Neural Network via Attention Map, VISIGRAPP 2021 | 专家编辑注意力图，再微调网络对齐它 |

## 2. 约束判断依据（实验 13）

| 文件 | 论文 | 和我们的关系 |
|---|---|---|
| 2-1_RightForRightReasons | Ross et al., Right for the Right Reasons, IJCAI 2017 | 实验 13 ① 的方法来源：惩罚标注掩码外的输入梯度 |
| 2-2_GradMask | Simpson et al., GradMask: Reduce Overfitting by Regularizing Saliency, MIDL 2019 摘要 | 和实验 13 ① 最接近：小样本医学图像，用分割掩码约束 saliency |
| 2-3_SaliencyRedHerring | Saliency is a Possible Red Herring When Diagnosing Poor Generalization, ICLR 2021 | GradMask 类方法能把 saliency 拉到正确区域，但不一定改善泛化。这是对实验 13 ① 评估方式的提醒 |
| 2-4_HINT | Selvaraju et al., Taking a HINT, ICCV 2019 | **方法和实验 13 不同**：对中间层 Grad-CAM 重要性做成对排序。只有"监督注意力不等于模型依赖它"这个发现可以类比 |
| 2-5_NoiseOrSignal | Xiao et al., Noise or Signal: The Role of Image Backgrounds in Object Recognition, ICLR 2021 | 模型对背景的依赖，以及换背景的测试方法 |
| 2-6_SegAwareConv | Harley et al., Segmentation-Aware Convolutional Networks Using Local Attention Masks, ICCV 2017 | 实验 13 ② 的先例：用局部掩码给卷积邻域加权 |

## 3. 把拟合放进网络（实验 14）

| 文件 | 论文 | 和我们的关系 |
|---|---|---|
| 3-1_DiffLeastSquaresLane | Van Gansbeke et al., End-to-end Lane Detection through Differentiable Least-Squares Fitting, ICCVW 2019 | 权重图 + 可微加权最小二乘拟合，结构和实验 14 几乎一样 |
| 3-2_DeepHoughTransform | Deep Hough Transform for Semantic Line Detection（下载到的是 TPAMI 2021 扩展版；会议版是 ECCV 2020） | 沿候选直线聚合特征到参数空间（实验 0 的聚合层是同类） |
| 3-3_DeepHoughLinePriors | Lin, Pintea, van Gemert, Deep Hough-Transform Line Priors, ECCV 2020 | 用可训练的 Hough 模块把几何先验放进网络 |

## 4. GPR 领域

| 文件 | 论文 | 说明 |
|---|---|---|
| （未下载） | Jin et al., GPR-Former, IEEE TGRS 2024, DOI 10.1109/TGRS.2024.3406154 | 不是开放获取，需要通过学校的 IEEE Xplore 下载。论文已引用；R2-3 要求和它区分 |
| 4-2_GPR-FasterRCNN | Buried Object Detection from B-Scan GPR Data Using Faster-RCNN, arXiv 1803.08414 | 早期把通用检测器用于双曲线检测 |
| 4-3_DeepMask-GPR | Liu et al., A Novel Automatic Detection and Positioning Strategy for Buried Cylindrical Objects Based on B-Scan GPR Images, Electronics 2025, 14, 4799 | DeepMask-GPR：基于 Mask R-CNN，做检测、顶点定位和坐标换算 |
