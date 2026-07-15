# 电价母数据 master_price_2020_2025

**按 UTC 逐小时统一时间轴,不切样本。后续换特征直接取列。**

- 文件:`master_price_2020_2025.npz`(取列用)/ `.csv`(查看用)
- 时间点:**52607**,范围 2020-01-01 00:00 → 2025-12-31 22:00(UTC)
- **逐小时连续(相邻间隔全 = 3600s,无缺口),无 NaN** —— 已审计
- 时间键:`unix`(UTC 秒)。日历列 hour/dow/month 为**柏林本地时**,holiday 为德国法定假日。

## 列(单位)

| 列 | 含义 | 单位 | 来源 |
|---|---|---|---|
| `price` | DE/LU 日前电价(目标) | EUR/MWh | energy-charts(SMARD/ENTSO-E),2025的15min已均值到小时 |
| `ws100` | 风速 @100m(德国) | m/s | Copernicus C3S Energy `sis-energy-derived-reanalysis`(NUTS0,陆地+纬度面积平均) |
| `ws10` | 风速 @10m | m/s | 同上 |
| `ghi` | 地表下行短波辐照度 | W/m² | 同上 |
| `load` | 实际负荷 | MW | energy-charts(15min→小时) |
| `wind_on` | 风电出力(陆上) | MW | 同上 |
| `wind_off` | 风电出力(海上) | MW | 同上 |
| `solar` | 光伏出力 | MW | 同上 |
| `resid` | 残余负荷 = load−风−光 | MW | 同上 |
| `hour` | 小时(本地) | 0–23 | 由 unix 导出 |
| `dow` | 星期(本地) | 0–6 | 同 |
| `month` | 月(本地) | 0–11 | 同 |
| `hol` | 德国法定假日 | 0/1 | 硬编码 2020–2025 |

## 论文同款特征子集(对标用)

论文电价模型只用:`price`(历史)+ 日历(hour/dow/month/hol)+ **2 气象**。
- 气象 = **`ws100` + `ghi`**(经消融:100m 优于 10m,见 quick_wind_ablation)。
- `ws10` / `load` / `wind_*` / `solar` / `resid` 是**额外候选驱动**,论文未用;换特征实验时可取。

## 划分(与论文一致,按目标时间)

- 训练:2020-10-01 ~ 2023-12-31
- 验证:2024 全年
- 测试:2025 全年
- 2020-01~09 仅作 lookback 上下文,不当目标。
- 注:**母数据不预切**;切分在建样本时按 `unix` 边界做(见 task6_price_paper.py)。

## 校准证据

Persistence(price[t-168])test RMSE = **49.44** ≈ 论文 49.51(差 0.14%),佐证电价/σ/划分/口径与论文对齐。

## 保真度说明

气象用的就是论文 ref 51 同一数据集(DOI 10.24381/cds.4bd77450),聚合方法相同;仅变量选择/标准化/重采样等论文未写明的小预处理可能微差 → "高度可比",非逐位复刻。

## 源文件(可重建)

`prep_price_paper.py`(电价+ERA5)、`build_master.py`(并入出力)、原始:`price_de_lu_2020_2025.npz`、`gen_de_2020_2025.npz`、ERA5 CSV(H_ERA5*.csv)。
