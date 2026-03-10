# FlickCD 知识蒸馏损失函数数学定义
本项目的损失函数由 **任务监督损失（Hard Loss）** 和 **知识蒸馏损失（Soft Loss）** 两大部分组成。

## 1. 任务监督损失 (Hard Loss)
Hard Loss 强制学生模型学习地物变化的真值（Ground Truth）。它结合了 **二元交叉熵损失 (BCE)** 和 **Dice 损失**，并应用了 **深层监督 (Deep Supervision)** 策略。

$ L_{hard} = \frac{1}{3} \sum_{i=0}^{2} (L_{BCE}(M_i, GT) + L_{Dice}(M_i, GT)) $

其中 $ M_i $ 代表学生模型在三个不同尺度输出的变化检测掩码。



### 1.1 Dice Loss
用于处理正负样本不平衡（如变化区域远小于背景区域）：



$ L_{Dice} = 1 - \frac{2 \sum (P \cdot Y) + \epsilon}{\sum P + \sum Y + \epsilon} $

+ $ P $: 预测概率图（Sigmoid 输出）
+ $ Y $: 真实标签 (GT)
+ $ \epsilon $: 平滑因子（代码中 `smooth=1.0`）
+ Sigmoid 归一化：首先通过 preds = torch.sigmoid(logits) 将网络输出映射到 $[0, 1]$ 之间，表示每个像素属于“变化区域”的概率。
+ 展平处理 (Flatten)：使用 view(preds.size(0), -1) 将空间维度的 $H \times W$ 展平为一维向量，但保留 Batch 维度。这样计算时会将整张图视作一个整体。
+ 计算交集 (Intersection)：通过 (preds * targets).sum(1) 计算。因为 $Y \in \{0, 1\}$，只有在真值为 1 的位置，预测值的概率才会被计入交集。
+ 计算分母 (Union)：通过 preds.sum(1) + targets.sum(1) 计算。这包含了预测图中所有像素的概率总和以及真值图中 1 的总个数。
+ 平滑项 (Smooth)：代码设置了 self.smooth = 1.0。这个 $\epsilon$ 有两个作用：防止分母为 0 导致的数值异常。在真值和预测都为空（全黑背景）时，确保 Dice 系数为 1（Loss 为 0）。
---

## 2. 响应蒸馏损失 (Logit Loss)
该损失让学生模型模仿教师模型输出的概率分布，有助于过滤背景噪声。

$ L_{logit} = \frac{1}{3} \sum_{i=0}^{2} \| \sigma(M_i^s) - \sigma(Up(M_i^t)) \|^2_2 $

+ $ \sigma $: Sigmoid 激活函数
+ $ Up $: 双线性插值上采样（用于对齐教师与学生的输出尺寸）
+ $ M^s, M^t $: 分别为学生和教师的 Logits 输出

---

## 3. 关系蒸馏损失 (Relation Loss)
基于 **DIST (Distillation from Stronger Teacher)** 论文的思想，通过维持特征图内 Patch 之间的相似性矩阵来传递结构化知识。

### 3.1 相似性矩阵计算
首先对特征图进行空间池化和归一化，计算特征点间的 Gram 矩阵：



$ A = \tilde{F} \cdot \tilde{F}^T $

其中 $ \tilde{F} $ 是平铺（Flatten）并 L2 归一化后的特征块。

### 3.2 损失函数
$ L_{relation} = \| A^s - A^t \|^2_F $

该损失计算学生和教师相似性矩阵之间的均方误差（MSE），确保学生学习到特征的空间相关性。
### 3.3 核心逻辑：两个维度的关联
DISTLoss 将特征蒸馏拆分为两个互补的维度：空间维度（Intra-class）和通道维度（Inter-class）。
+ 空间相关性 (Spatial Correlation)：在同一通道内，计算像素与像素之间的相关性。这有助于学生学习目标的几何结构和形状。
+ 通道相关性 (Channel Correlation)：在同一像素点上，计算通道与通道之间的相关性。这有助于学生学习类别语义的关联（例如，模型应该知道“道路”和“汽车”在语义上比“道路”和“建筑物”更相关）。

### 3.3.2 数学实现步骤
代码中的 cosine_similarity 函数实际上执行了中心化（去均值）的余弦相似度，这等同于皮尔逊相关系数：
第一步：特征预处理
特征图被展平并进行中心化处理，使得每个向量的均值为 0：
$$\bar{f} = f - \text{mean}(f)$$
第二步：计算相关性
使用 F.normalize 进行 L2 归一化，然后计算点积，得到相关性得分：
$$\rho(s, t) = \frac{\sum (s - \mu_s)(t - \mu_t)}{\sqrt{\sum (s - \mu_s)^2 \sum (t - \mu_t)^2}}$$
第三步：计算损失
相关性越高，损失越小：
+ 空间损失 (loss_intra)：1.0 - spatial_corr.mean()
+ 通道损失 (loss_inter)：1.0 - channel_corr.mean()

---

## 4. 变分信息蒸馏 (VID Loss)
VID 通过回归器预测教师特征的分布，并引入可学习的方差项。

$ L_{VID} = \frac{1}{2} \sum \left( \log(\sigma^2) + \frac{(F^t - \mu(F^s))^2}{\sigma^2} \right) $

+ $ \mu(F^s) $: 学生特征经过回归器后的预测值。
+ $ \sigma^2 $: 通过可学习参数 $ \alpha $ 计算得到的变分方差（$ \sigma^2 = \text{Softplus}(\alpha) + \epsilon $）。

---

## 5. DINO 自蒸馏损失 (DINO Loss)
用于增强特征表示，通过多维度的投影头进行中心化和锐化处理后的交叉熵。

$ L_{DINO} = -P^t \log(P^s) $

其中 $ P^s $ 和 $ P^t $ 是经过 Softmax 归一化后的概率分布：



$ P = \text{softmax}\left(\frac{g(F) - C}{\tau}\right) $

+ $ g $: 投影头（Projector）
+ $ C $: 中心化项（Centering）
+ $ \tau $: 温度系数（Temperature）

---


