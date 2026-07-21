# 数据说明

`random_independent_supports.csv` 保存独立随机 support，`permutation_coverage.csv` 保存 PC 覆盖度，两个 run-config 文件固定初始与确认矩阵，`environment_146.json` 记录原环境。输入仍是 20 位二值完整真值表上的 K=8 纯 XOR。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中重新生成数据和划分；`run` 执行初始矩阵，`confirm` 执行确认矩阵。

