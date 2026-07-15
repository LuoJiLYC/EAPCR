# Lemma1 EAPCR 交互恢复实验整理

## 1. 数据设置

本实验使用合成二值特征数据，用于检验 EAPCR 是否能够从交互矩阵中恢复具有正交互增益的特征对。

- 特征数：60
- 训练样本数：20,000
- 测试样本数：5,000
- 真实正交互增益特征对：8 对注入 XOR 特征对
- 边际 MI trap 特征对：8 对
- 加性特征数：0
- 交互项系数：beta_int = 1.2
- 特征相关参数：rho = 0.05
- 评估的无序特征对总数：1,770 对

标签按概率采样生成：

```text
logit = beta_int * sum_k(2 * parity_k - 1)
P(y = 1 | x) = sigmoid(logit)
y ~ Bernoulli(P(y = 1 | x))
```

由于标签是从 Bernoulli 分布中采样的，即使模型知道完整真实生成机制，分类准确率也存在 Bayes 理论上限。本实验当前参数下：

```text
Bayes accuracy upper bound = E_x[sigmoid(|logit(x)|)] = 0.82506
```

特征重排只改变特征位置，不改变样本标签生成机制，因此原顺序和重排后的理论准确率上限相同。

实验包含两组数据顺序：

- 原顺序：保留数据生成后的特征顺序。
- 重排后：使用 seed = 20260714 对特征顺序重新排列。

重排实验用于检验 EAPCR 的交互恢复结果是否依赖原始特征邻近结构。

## 2. 最终模型设置

两组实验使用相同的最终 EAPCR 模型版本。

- 模型：full EAPCR
- Embedding dimension：32
- CNN channels：32, 64
- CNN pooling size：8
- Hidden layer width：256
- Batch size：256
- Learning rate：5e-4
- Weight decay：1e-5
- Epochs：20
- 随机种子：0 到 9

分类准确率报告 10 个随机种子的测试集平均值。交互矩阵使用 10 个随机种子的 mean GIU 矩阵。

## 3. 实验结果

| 数据顺序 | 理论准确率上限 | 测试准确率 | 交互矩阵 PR-AUC (AP) | 最优阈值 | 预测特征对数 | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原顺序 | 0.82506 | 0.80916 | 0.76055 | 0.008938 | 7 | 6 | 1 | 2 | 0.857 | 0.750 | 0.800 |
| 重排后 | 0.82506 | 0.81184 | 0.40772 | 0.001311 | 5 | 3 | 2 | 5 | 0.600 | 0.375 | 0.462 |

原顺序实验在最优 F1 阈值下，从 8 对真实正交互增益特征对中识别出 6 对。重排后实验在相同阈值选择规则下，从 8 对真实正交互增益特征对中识别出 3 对。

两组实验的测试准确率均接近理论上限 0.82506，说明模型已经学习到主要预测信号。交互恢复质量仍存在差异，说明分类准确率不能单独反映模型是否恢复了注入的交互结构。

## 4. 真实交互对与边际 MI trap 对

绿色块表示真实正交互增益特征对。紫色块表示边际 MI trap 特征对。

### 原顺序

![原顺序真实交互对与边际 MI trap 对](fig_true_G_vs_marginal_MI_pairs_original.png)

### 重排后

![重排后真实交互对与边际 MI trap 对](fig_true_G_vs_marginal_MI_pairs_reordered.png)

## 5. EAPCR 交互发现结果

以下图展示 mean GIU 在最优 F1 阈值下的二值化交互发现结果。混淆矩阵单独展示对应的特征对分类结果。

### 原顺序

![原顺序 EAPCR GIU 交互发现](fig_eapcr_giu_discovery_original.png)

![原顺序混淆矩阵](fig_eapcr_confusion_original.png)

### 重排后

![重排后 EAPCR GIU 交互发现](fig_eapcr_giu_discovery_reordered.png)

![重排后混淆矩阵](fig_eapcr_confusion_reordered.png)

## 6. 结果解释

原顺序下，mean GIU 对真实交互结构的排序较好。最优阈值选择 7 对特征，其中 6 对为真实正交互增益特征对，Precision 为 0.857，Recall 为 0.750，F1 为 0.800，PR-AUC 为 0.76055。

重排后，模型测试准确率仍为 0.81184，与原顺序接近，并且同样接近理论准确率上限 0.82506。mean GIU 对真实交互对的排序下降。最优阈值选择 5 对特征，其中 3 对为真实正交互增益特征对，Precision 为 0.600，Recall 为 0.375，F1 为 0.462，PR-AUC 为 0.40772。

该实验表明，GIU 更直接对应本文关心的交互恢复问题。准确率衡量预测性能，GIU 的 Precision、Recall、F1 和 PR-AUC 衡量 EAPCR 是否从交互矩阵中识别出注入的正交互增益特征对。
