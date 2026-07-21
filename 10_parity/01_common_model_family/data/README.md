# 数据说明

数据不是外部下载数据集，而是由 `code/boundary_experiment.py` 确定性生成的 20 位二进制完整真值表（2^20 个样本）。标签为指定 K 个有效位的 XOR。`formal_boundary_positions.csv` 固定 55 个 support 任务，`formal_boundary_run_config.csv` 固定 6,600 次运行矩阵，`formal_boundary_environment_146.json` 记录原运行环境。

运行 `code/reproduce.ps1 -Action prepare` 后，重新生成的数据、划分和运行配置写入本目录的 `generated/`，不会覆盖已交付配置。

