# 数据说明

数据由 `code/interaction_supplement_experiment.py` 确定性生成。输入为 20 位二值向量，标签为有效位的纯 XOR；K∈{4,8,12}，覆盖相邻/非相邻布局、固定 support、100k/500k 训练规模和 5 个 seed。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中生成完整运行矩阵与划分记录。

