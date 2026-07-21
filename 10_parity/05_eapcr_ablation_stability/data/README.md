# 数据说明

数据由 `code/interaction_supplement_experiment.py` 确定性生成。输入为 20 位二值向量，标签为 K∈{8,12} 个有效位的纯 XOR；包含 100k/200k/500k 训练量、两种布局、每种布局 5 个 support 和 10 个 seed。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中生成完整运行矩阵与划分记录。

