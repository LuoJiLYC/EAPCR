# Parity 八组实验复现包

本目录只保留 8 组文章相关实验的必要材料。旧分片结果、重复压缩包、服务器专用调度脚本、旧报告生成器、审计过程文本和缓存文件已移除。

## 目录结构

每个实验目录统一为：

```text
实验目录/
├─ data/       固定配置、support、划分记录或确定性数据生成说明
├─ code/       实验代码、requirements.txt、reproduce.ps1
├─ results/    raw/逐运行结果、summary/汇总结果、reproduced/未来复现输出
└─ README.md   实验简介和运行命令
```

合成数据不保存为百万行静态副本。每个实验的 `data/README.md` 说明生成规则；`code/reproduce.ps1 -Action prepare` 会在 `data/generated/` 中确定性重建数据、support 和划分。

## 八组实验

| 目录 | 实验 | 参考运行数 |
|---|---|---:|
| `01_common_model_family` | 6 个 parity 阶数、8 个训练量和 5 个模型族 | 6,600 |
| `02_transformer_target_structure` | Transformer 纯 parity 与两两中间结构目标对照 | 720 |
| `03_transformer_hparam_long_training` | Transformer 超参数与延长训练控制 | 1,290 |
| `04_xgboost_depth` | XGBoost 深度边界 | 1,200 |
| `05_eapcr_ablation_stability` | EAPCR 早期消融与训练稳定性 | 2,400 |
| `06_p1_kernel_mlp` | EAPCR kernel 与 MLP 对照 | 1,500 |
| `07_round1_confirmation_generalization` | 样本效率、未见配置泛化和分支对照 | 1,800 |
| `08_round2_capacity_support_pc` | 容量匹配、独立 support 和 PC 机制确认 | 1,400 |

参考结果合计 16,910 条非重复运行记录。

每个实验的报告和离线 HTML 审计文件均已移到 `20260720/报告/10_parity/`，不会进入 GitHub 发布树。实验 01–06 的 `results/summary/paper_factorial_summary.csv` 和 `paper_threshold_summary.csv` 提供可复算的完整因子与阈值汇总。

## 复现方法

进入任一实验目录后执行：

```powershell
python -m pip install -r .\code\requirements.txt
.\code\reproduce.ps1 -Action prepare
.\code\reproduce.ps1 -Action run -ShardCount 1 -ShardIndex 0
```

实验 08 另有 `-Action confirm`。完整矩阵计算量很大，正式复现应按 README 中的参数切分多个 shard。参考结果永不被覆盖；新结果写入 `results/reproduced/`。

## 完整性检查

```powershell
python .\verify_package.py
```

检查内容包括目录规范、Python 语法、参考 CSV 行数、run_id 唯一性、运行状态和 SHA-256 清单。当前交付机器的默认 Python 环境没有安装 PyTorch，因此本轮没有重新训练；安装 `code/requirements.txt` 后即可运行。
