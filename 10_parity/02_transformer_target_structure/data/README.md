# 数据说明

数据由 `code/decomposable_transformer_experiment.py` 确定性生成，无需保存百万行原始真值表。输入为 20 位二值向量，目标为 `XOR_j(X[a_j] AND X[b_j])`；K∈{4,8,12}，包含相邻/非相邻布局、每种布局 5 个 support 和 3 个 seed。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中生成本实验的完整运行矩阵与划分记录。

