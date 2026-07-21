# 数据说明

`positions_remaining.csv` 固定两类 K=8 support，`run_config.csv` 固定 1,800 次运行矩阵，`environment_146.json` 记录原环境。数据由 `code/remaining_eapcr_experiments.py` 确定性生成，包括普通 IID 留出和有效位配置互斥的 180/38/38 训练/验证/测试划分。

运行 `code/reproduce.ps1 -Action prepare` 会在 `generated/` 中重新生成数据、划分和配置，不覆盖交付记录。

