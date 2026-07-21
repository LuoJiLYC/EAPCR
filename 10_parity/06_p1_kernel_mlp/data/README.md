# 数据说明

数据由 `code/p1_eapcr_mlp_kernel_experiment.py` 确定性生成。输入为 20 位二值向量，标签为 K∈{8,12} 个有效位的纯 XOR；包含 adjacent 与 PC-aligned dispersed 布局、每种布局 5 个 support、10k/50k/100k 训练量和 5 个 seed。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中生成完整运行矩阵、support 与划分记录。

