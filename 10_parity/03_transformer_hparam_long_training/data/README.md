# 数据说明

数据由 `code/interaction_supplement_experiment.py` 确定性生成。输入为 20 位二值向量，标签为 K∈{4,8,12} 个有效位的纯 XOR；本实验实际分析 K=8、12 的 Transformer 超参数和延长训练条件。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中生成运行矩阵、support、数据划分和环境记录。

