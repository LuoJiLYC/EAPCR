from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd


CLASSIFICATION = {
    "HeartD", "Lung", "Kidney", "Hepatitis", "HeartF", "Liver", "BreastW",
    "Dermatology", "Thyroid", "HCC", "BreastC", "COVID", "Airlines", "German",
    "Online", "DI-Bandgap", "PV-Stab",
}
TASK_ORDER = [
    "HeartD", "Lung", "Kidney", "Hepatitis", "HeartF", "Liver", "BreastW",
    "Dermatology", "Thyroid", "HCC", "BreastC", "COVID", "Airlines", "German",
    "Online", "Bike", "Beijing", "Belarus", "DI-Bandgap", "BandgapReg", "PV-Stab",
    "Coercive",
]
MODEL_ORDER = [
    "DT", "RF", "GBDT", "CatBoost", "XGBoost", "LightGBM", "SVM",
    "LogReg/LinearReg", "TabPFN", "EAPCR",
]


def esc(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def md_table(rows: list[dict[str, object]], columns: list[tuple[str, str]]) -> str:
    lines = ["| " + " | ".join(label for _, label in columns) + " |"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        lines.append("| " + " | ".join(esc(row.get(key, "")) for key, _ in columns) + " |")
    return "\n".join(lines)


def literal_assignments(path: Path) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    result: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        key, value = node.targets[0].id, node.value
        try:
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "_env":
                result[key] = ast.literal_eval(value.args[1])
            elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "getenv" and len(value.args) > 1:
                result[key] = ast.literal_eval(value.args[1])
            else:
                result[key] = ast.literal_eval(value)
        except (ValueError, TypeError):
            pass
    return result


def resolve_node(node: ast.AST, config: dict[str, object]) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return config.get(node.id, node.id)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
        name = ast.literal_eval(node.args[1])
        default = ast.literal_eval(node.args[2]) if len(node.args) > 2 else ""
        return config.get(name, default)
    return ast.unparse(node)


def build_hyperparameters(code_dir: Path) -> pd.DataFrame:
    rows = []
    for task_dir in sorted(code_dir.glob("[0-9][0-9]_*")):
        dataset = task_dir.name.split("_", 1)[1]
        eapcr = task_dir / "06_eapcr"
        cfg = literal_assignments(eapcr / "config.py")
        tree = ast.parse((eapcr / "model.py").read_text(encoding="utf-8"))
        convs, hidden = [], []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr == "Conv2d":
                kw = {item.arg: item.value for item in node.keywords}
                convs.append({k: resolve_node(kw[k], cfg) for k in ("out_channels", "kernel_size", "stride", "padding")})
            elif node.func.attr == "Linear" and len(node.args) >= 2 and "flat_dim" in ast.unparse(node.args[0]):
                hidden.append(resolve_node(node.args[1], cfg))
        per_branch = max(1, len(convs) // 2)
        spec = "; ".join(
            f"out={x['out_channels']}, k={x['kernel_size']}, s={x['stride']}, p={x['padding']}"
            for x in convs[:per_branch]
        )
        rows.append(
            {
                "dataset": dataset,
                "global_bins": cfg.get("global_bins"),
                "custom_bins": "{}",
                "seed": cfg.get("seed", 42),
                "embed_dim": cfg.get("embed_dim"),
                "dropout_prob": cfg.get("dropout_prob"),
                "epochs": cfg.get("epochs"),
                "batch_size": cfg.get("batch_size"),
                "learning_rate": cfg.get("learning_rate"),
                "optimizer": "Adam",
                "weight_decay": cfg.get("weight_decay", 0.0),
                "conv_layers_per_branch": per_branch,
                "conv_spec_per_branch": spec,
                "mlp_hidden_branch_1": hidden[0] if hidden else "",
                "mlp_hidden_branch_2": hidden[1] if len(hidden) > 1 else (hidden[0] if hidden else ""),
                "early_stopping_patience": cfg.get("patience", ""),
                "selection_source": "targeted fixed-fold search" if dataset in {"BandgapReg", "Coercive"} else "archived task-specific configuration",
            }
        )
    return pd.DataFrame(rows)


def build_dataset_files(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    process = pd.read_excel(root / "data" / "data_process.xlsx", sheet_name="preprocessing").fillna("")
    task_dirs = sorted((root / "data").glob("[0-9][0-9]_*"))
    if len(task_dirs) != 22 or len(process) != 22:
        raise ValueError("Expected 22 data directories and 22 preprocessing rows")
    manifest, features = [], []
    for task_dir, (_, note) in zip(task_dirs, process.iterrows()):
        dataset = task_dir.name.split("_", 1)[1]
        csvs = sorted(task_dir.glob("*.csv"))
        used = next((p for p in csvs if "processed" in p.stem), csvs[-1])
        frame = pd.read_csv(used)
        label = str(frame.columns[-1])
        x = frame.iloc[:, :-1]
        y = frame.iloc[:, -1]
        if dataset in CLASSIFICATION:
            counts = y.value_counts(dropna=False).sort_index()
            label_summary = "; ".join(f"{k}:{int(v)}" for k, v in counts.items())
            task_type = "classification"
        else:
            label_summary = f"min={y.min():.6g}; max={y.max():.6g}; mean={y.mean():.6g}; std={y.std(ddof=0):.6g}"
            task_type = "regression"
        preprocessing = "；".join(
            text for text in [str(note.get("缺失值处理", "")).strip(), str(note.get("其他处理", "")).strip()] if text
        ) or "归档表未记录额外处理"
        manifest.append(
            {
                "dataset": dataset,
                "task_type": task_type,
                "data_file": used.relative_to(root).as_posix(),
                "raw_files": "; ".join(p.relative_to(root).as_posix() for p in csvs if p != used),
                "samples": len(frame),
                "features": x.shape[1],
                "label_column": label,
                "label_unique": y.nunique(dropna=False),
                "label_summary": label_summary,
                "label_mapping": str(note.get("标签映射", "")).strip(),
                "numeric_feature_count": len(x.select_dtypes(exclude=["object", "category", "bool"]).columns),
                "categorical_feature_count": len(x.select_dtypes(include=["object", "category", "bool"]).columns),
                "missing_cells": int(frame.isna().sum().sum()),
                "preprocessing": preprocessing,
                "source_reference": str(note.get("Link", "")).strip(),
            }
        )
        for index, column in enumerate(x.columns, start=1):
            series = x[column]
            if pd.api.types.is_numeric_dtype(series):
                kind = "numeric-discrete" if series.nunique(dropna=True) <= 20 else "numeric-continuous"
            else:
                kind = "categorical/text"
            features.append(
                {
                    "dataset": dataset,
                    "feature_index": index,
                    "feature_name": column,
                    "dtype": str(series.dtype),
                    "unique_values": int(series.nunique(dropna=True)),
                    "missing_values": int(series.isna().sum()),
                    "inferred_storage_kind": kind,
                }
            )
    return pd.DataFrame(manifest), pd.DataFrame(features)


def consolidate_tuning(report_dir: Path) -> pd.DataFrame:
    final_path = report_dir / "eapcr_tuning_results.csv"
    legacy = [
        ("BandgapReg", "round1", report_dir / "eapcr_tuning_bandgapreg.csv"),
        ("Coercive", "round1", report_dir / "eapcr_tuning_coercive.csv"),
        ("Coercive", "round2", report_dir / "eapcr_tuning_coercive_round2.csv"),
        ("Coercive", "round3_bins", report_dir / "eapcr_tuning_coercive_round3_bins.csv"),
        ("Coercive", "round4_kernel", report_dir / "eapcr_tuning_coercive_round4_kernel.csv"),
    ]
    if any(path.exists() for _, _, path in legacy):
        frames = []
        for task, round_name, path in legacy:
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            frame.insert(0, "round", round_name)
            frame.insert(0, "task", task)
            frame.insert(0, "trial_id", [f"{task}-{round_name}-{i:02d}" for i in range(1, len(frame) + 1)])
            frames.append(frame)
        tuning = pd.concat(frames, ignore_index=True)
        tuning["selected_final"] = False
        tuning.loc[(tuning.task == "BandgapReg") & (tuning.tag == "hidden256"), "selected_final"] = True
        tuning.loc[(tuning.task == "Coercive") & (tuning.tag == "kernel5_bestbase"), "selected_final"] = True
        tuning.to_csv(final_path, index=False, encoding="utf-8-sig")
        return tuning
    return pd.read_csv(final_path)


def fmt(mean: float, std: float, metric: str) -> str:
    digits = 2 if metric == "RMSE" and abs(mean) >= 10 else 4
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def result_matrix(results: pd.DataFrame, datasets: list[str], metric: int) -> str:
    name_col, mean_col, std_col = f"metric{metric}_name", f"metric{metric}_mean", f"metric{metric}_std"
    rows = []
    for dataset in datasets:
        sub = results[results.dataset == dataset].set_index("model")
        row = {"dataset": dataset}
        for model in MODEL_ORDER:
            rec = sub.loc[model]
            row[model] = fmt(float(rec[mean_col]), float(rec[std_col]), str(rec[name_col]))
        rows.append(row)
    return md_table(rows, [("dataset", "数据集")] + [(m, "LinearReg" if m == "LogReg/LinearReg" else m) for m in MODEL_ORDER])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the detailed scientific-task report and support tables.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()
    report_dir = root / "report"
    report_dir.mkdir(exist_ok=True)

    datasets, feature_dict = build_dataset_files(root)
    hypers = build_hyperparameters(root / "code")
    tuning = consolidate_tuning(report_dir)
    results = pd.read_csv(root / "results" / "results.csv")
    ranks = pd.read_csv(root / "ranking_figure" / "results_acc_r2_rank.csv").set_index("Model")

    datasets.to_csv(report_dir / "dataset_manifest.csv", index=False, encoding="utf-8-sig")
    feature_dict.to_csv(report_dir / "dataset_features.csv", index=False, encoding="utf-8-sig")
    hypers.to_csv(report_dir / "eapcr_hyperparameters.csv", index=False, encoding="utf-8-sig")

    overall = []
    for model in MODEL_ORDER:
        values = ranks.loc[model, TASK_ORDER].astype(float)
        overall.append({"model": model, "mean_rank": f"{values.mean():.3f}", "median_rank": f"{values.median():.1f}", "wins": int((values == 1).sum()), "top3": int((values <= 3).sum())})

    eapcr_rows = []
    for dataset in TASK_ORDER:
        rec = results[(results.dataset == dataset) & (results.model == "EAPCR")].iloc[0]
        eapcr_rows.append({
            "dataset": dataset,
            "metric1": rec.metric1_name,
            "value1": fmt(rec.metric1_mean, rec.metric1_std, rec.metric1_name),
            "metric2": rec.metric2_name,
            "value2": fmt(rec.metric2_mean, rec.metric2_std, rec.metric2_name),
            "rank": int(ranks.loc["EAPCR", dataset]),
        })

    winner_rows = []
    for dataset in TASK_ORDER:
        sub = results[results.dataset == dataset].copy()
        best = sub.metric1_mean.max()
        winners = ", ".join(sub.loc[sub.metric1_mean == best, "model"])
        winner_rows.append({"dataset": dataset, "metric": sub.metric1_name.iloc[0], "winner": winners, "score": f"{best:.4f}", "eapcr_rank": int(ranks.loc["EAPCR", dataset])})

    feature_sections = []
    for row in datasets.to_dict("records"):
        names = feature_dict.loc[feature_dict.dataset == row["dataset"], "feature_name"].tolist()
        source = row["source_reference"] or "归档预处理表未提供来源"
        feature_sections.append(
            f"### {row['dataset']}\n\n"
            f"- 数据文件：`{row['data_file']}`；样本 {row['samples']}，特征 {row['features']}。\n"
            f"- 标签：`{row['label_column']}`；{row['label_summary']}。"
            + (f" 标签映射：{row['label_mapping']}。" if row["label_mapping"] else "") + "\n"
            f"- 特征：{', '.join(f'`{name}`' for name in names)}。\n"
            f"- 预处理：{row['preprocessing']}；当前建模表缺失单元格 {row['missing_cells']}。\n"
            f"- 来源：{source}"
        )

    baseline_rows = [
        {"model": "DT", "settings": "sklearn 决策树；分类 class_weight=balanced，random_state=42；回归使用归档默认值"},
        {"model": "RF", "settings": "200 trees；max_features=sqrt；分类 class_weight=balanced；random_state=42；n_jobs=-1"},
        {"model": "GBDT", "settings": "HistGradientBoosting；learning_rate=0.05，max_depth=3，max_iter=200，random_state=42"},
        {"model": "CatBoost", "settings": "CatBoostClassifier/Regressor；random_seed=42，silent；归档代码把外层测试折传入 eval_set"},
        {"model": "XGBoost", "settings": "500 trees；max_depth=6；learning_rate=0.05；subsample=0.8；colsample_bytree=0.8；random_state=42"},
        {"model": "LightGBM", "settings": "500 trees；learning_rate=0.05；num_leaves=31；subsample=0.8；colsample_bytree=0.8；random_state=42"},
        {"model": "SVM/SVR", "settings": "RBF kernel；C=1；gamma=scale；分类 class_weight=balanced；输入标准化"},
        {"model": "LogReg/LinearReg", "settings": "分类：L2、C=1、lbfgs、max_iter=1000、balanced；回归：LinearRegression 默认设置"},
        {"model": "TabPFN", "settings": "TabPFNClassifier/Regressor；ignore_pretraining_limits=True；设备由 TABPFN_DEVICE 指定"},
        {"model": "EAPCR", "settings": "双分支关系表示 + 2D CNN + MLP；Adam；逐数据集配置见完整参数表"},
    ]

    selected = tuning[tuning.selected_final.astype(str).str.lower() == "true"].copy()
    selected_rows = []
    for _, row in selected.iterrows():
        selected_rows.append({"task": row.task, "tag": row.tag, "config": f"bins={row.global_bins}, embed={row.embed_dim}, dropout={row.dropout_prob}, epochs={row.epochs}, batch={row.batch_size}, lr={row.learning_rate}, kernel={row.cnn_kernel_size}, channels={row.cnn_out_channels}, hidden={row.mlp_hidden}, patience={row.patience}", "R2": f"{row.mean_r2:.6f} ± {row.std_r2:.6f}", "RMSE": f"{row.mean_rmse:.6f} ± {row.std_rmse:.6f}"})

    sections: list[tuple[str, str]] = []
    sections.append(("title", "# 科学表格数据实验复现、纠错与定向调参报告"))
    sections.append(("summary", "## 技术摘要\n\n本包覆盖 22 个数据集（17 个分类、5 个回归）、10 个模型和 220 个数据集—模型结果。最终中心值与标准差统一来自同一组五个外层折：中心值为算术平均，离散度为 NumPy 总体标准差（`ddof=0`）。在跨任务名次上，TabPFN、CatBoost、EAPCR 的平均名次分别为 2.318、2.773、2.864；EAPCR 在 5 个任务并列或单独排名第一、15 个任务进入前三。定向搜索后，BandgapReg 的 EAPCR 达到 R² 0.7349 ± 0.0365（第 2 名），Coercive 达到 R² 0.8288 ± 0.0523（第 5 名）。这些结果是归档协议的固定五折复现，不是独立测试集或嵌套交叉验证结果。"))
    sections.append(("findings", "## 跨任务比较显示 EAPCR 具有稳定竞争力\n\n排名图按每个任务的 Accuracy（分类）或 R²（回归）降序排名，平局取最小名次；雷达图越靠外表示名次越好。图形适合观察跨任务轮廓，精确名次应以 CSV 和下表为准。\n\n![22 个任务上的模型名次](../ranking_figure/fig_task_science_rank2.png)\n\n" + md_table(overall, [("model", "模型"), ("mean_rank", "平均名次"), ("median_rank", "中位名次"), ("wins", "第 1 名次数"), ("top3", "前 3 名次数")])))
    sections.append(("scope", "## 数据范围、标签和指标定义\n\n“特征数”指最终建模 CSV 中除最后一列标签以外的原始表格列数，不等于 one-hot 后矩阵维数。分类任务主指标为 Accuracy；Kidney、Dermatology、DI-Bandgap、PV-Stab 报告 macro-F1，其余二分类任务报告类别 1 的 F1。回归主指标为 R²，辅指标为 RMSE。\n\n" + md_table(datasets.to_dict("records"), [("dataset", "数据集"), ("task_type", "任务"), ("samples", "样本"), ("features", "特征"), ("label_column", "标签"), ("label_summary", "标签分布/范围"), ("missing_cells", "缺失单元格")])))
    sections.append(("features", "## 逐数据集特征、标签、预处理和来源\n\n完整逐列字典另见 `dataset_features.csv`；下面列出实际建模文件中的全部特征名。\n\n" + "\n\n".join(feature_sections)))
    sections.append(("design", "## 实验划分与统计设置\n\n- 分类：`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`；回归：`KFold(n_splits=5, shuffle=True, random_state=42)`。\n- 每折约 80% 训练、20% 外层测试；不存在额外独立验证集或最终留出测试集。\n- 表中 `mean ± std` 均表示五个固定外层折的均值与折间总体标准差，而不是五个随机种子。\n- 排名使用 Accuracy/R² 的五折均值，平局取并列最小名次。\n- 归档运行使用 `modelspackage`（除 TabPFN）和 `tabpfn` 两个 conda 环境；EAPCR 可使用两张 GPU 并行不同任务。"))
    sections.append(("models", "## 对比模型及关键参数\n\n" + md_table(baseline_rows, [("model", "模型"), ("settings", "归档代码中的关键设置")]) + "\n\n### EAPCR 完整逐任务参数\n\n卷积规格写作 `out/k/s/p`（输出通道、核大小、步长、padding），两个关系分支分别建模；完整机器可读表见 `eapcr_hyperparameters.csv`。\n\n" + md_table(hypers.to_dict("records"), [("dataset", "数据集"), ("global_bins", "bins"), ("embed_dim", "embed"), ("dropout_prob", "dropout"), ("epochs", "epochs"), ("batch_size", "batch"), ("learning_rate", "lr"), ("conv_spec_per_branch", "每分支卷积"), ("mlp_hidden_branch_1", "hidden-1"), ("mlp_hidden_branch_2", "hidden-2"), ("early_stopping_patience", "patience"), ("selection_source", "参数来源")])))
    sections.append(("tuning", f"## BandgapReg 与 Coercive 的定向搜索\n\nBandgapReg 共记录 18 个互异配置；Coercive 四轮共记录 49 行、47 个互异配置（跨轮有 2 个重复基准）。所有候选使用同一 `seed=42` 五折，以平均 R² 为主选择指标、RMSE 为辅助指标。由于候选选择和最终报告使用同一五折，这部分增益具有选择偏乐观，不能写成独立验证收益。完整 67 行结果已合并为 `eapcr_tuning_results.csv`。\n\n" + md_table(selected_rows, [("task", "任务"), ("tag", "最终候选"), ("config", "完整配置"), ("R2", "R² mean ± std"), ("RMSE", "RMSE mean ± std")])))
    sections.append(("results", "## 最终结果\n\n### 每个任务的最佳模型与 EAPCR 名次\n\n" + md_table(winner_rows, [("dataset", "数据集"), ("metric", "主指标"), ("winner", "最佳模型"), ("score", "最佳均值"), ("eapcr_rank", "EAPCR 名次")]) + "\n\n### EAPCR 逐任务结果\n\n" + md_table(eapcr_rows, [("dataset", "数据集"), ("metric1", "指标 1"), ("value1", "mean ± std"), ("metric2", "指标 2"), ("value2", "mean ± std"), ("rank", "主指标名次")]) + "\n\n### 分类 Accuracy\n\n" + result_matrix(results, [d for d in TASK_ORDER if d in CLASSIFICATION], 1) + "\n\n### 分类 F1\n\n" + result_matrix(results, [d for d in TASK_ORDER if d in CLASSIFICATION], 2) + "\n\n### 回归 R²\n\n" + result_matrix(results, [d for d in TASK_ORDER if d not in CLASSIFICATION], 1) + "\n\n### 回归 RMSE\n\n" + result_matrix(results, [d for d in TASK_ORDER if d not in CLASSIFICATION], 2)))
    sections.append(("limitations", "## 限制、不确定性与稳健性边界\n\n1. 多个脚本在分折前完成 one-hot、离散化或基数计算，严格评估应把所有数据依赖变换放入折内 pipeline。\n2. CatBoost 把外层测试折传入 `eval_set`；BandgapReg、PV-Stab、Coercive 的 EAPCR 还使用外层测试折监控训练/选择 epoch。因此外层测试折并非始终完全隔离。\n3. BandgapReg/Coercive 的调参和最终报告复用同一五折，存在模型选择偏差；更严格的结论需要嵌套交叉验证或预先锁定参数后的独立测试。\n4. `std` 仅反映固定五折间差异，不反映随机初始化、数据抽样或超参数选择的不确定性。\n5. Airlines–TabPFN 使用完整归档五折日志重放修正汇总，未重新执行约 22 小时的 CPU 推理；四位小数结果不变。\n6. 雷达图把任务顺序连接成面积，面积本身没有统计意义；论文解释应引用平均名次、逐任务名次和精确结果表。"))
    sections.append(("manuscript", "## 论文写作可用与不可用的表述\n\n可写：在固定 `seed=42` 的五折协议和逐数据集锁定配置下，表格报告五个外层折指标的算术均值与折间标准差；EAPCR 与九个基线在 22 个科学表格数据集上比较，并取得平均名次 2.864。\n\n不应写：结果来自完全独立最终测试集；EAPCR 参数由嵌套交叉验证无偏选出；标准差代表多随机种子训练不确定性；调参后的提升已经在独立验证集确认；平均名次差异具有统计显著性。"))
    sections.append(("reproduction", "## 复现步骤与交付文件\n\n```bash\ncd code\npython run_science_reproduction.py --work-dir ../work\npython collect_science_rerun.py ../work/rerun_logs --json ../results/results.json --csv ../results/results.csv --xlsx ../results/results.xlsx\npython generate_rank_figure.py\npython build_report.py\npython validate_package.py\n```\n\nTabPFN 环境可通过 `TABPFN_PYTHON` 指定，其他模型通过 `MODELSPACKAGE_PYTHON` 指定。定向调参可运行 `python run_targeted_tuning.py BandgapReg --selected-only` 或 `Coercive --selected-only`；去掉该参数可重放全部候选。临时日志、折内图和检查点统一写入 `work/`，汇总完成后可删除，不属于最终交付。"))
    sections.append(("next", "## 建议的下一步\n\n若论文需要强泛化结论，应在不改动当前复现结果的前提下新增一套严格协议：把预处理置于折内，对 BandgapReg/Coercive 使用嵌套五折选择参数，并用多随机种子或重复交叉验证量化训练不确定性。当前结果适合作为归档协议复现与代码纠错后的基准。"))
    sections.append(("questions", "## 仍需回答的问题\n\n- 正式论文是否采用当前“归档协议复现”定位，还是追加严格无泄漏评估？\n- 是否需要对平均名次执行 Friedman/Nemenyi 或配对非参数检验？\n- 数据许可证和材料学数据集的正式引用条目是否已进入主文献库？"))

    markdown = "\n\n".join(body for _, body in sections) + "\n"
    (report_dir / "experiment_report.md").write_text(markdown, encoding="utf-8")

    now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    sources = [
        {"id": "results", "label": "Final five-fold results", "path": "results/results.csv", "query": {"engine": "DuckDB", "sql": "SELECT * FROM read_csv_auto('results/results.csv')", "description": "220 corrected dataset-model result records", "language": "SQL", "tables_used": ["results/results.csv"], "metric_definitions": ["Classification: Accuracy and task-specific F1", "Regression: R2 and RMSE", "Variability: five-fold population standard deviation (ddof=0)"]}},
        {"id": "datasets", "label": "Dataset manifest", "path": "report/dataset_manifest.csv", "query": {"engine": "DuckDB", "sql": "SELECT * FROM read_csv_auto('report/dataset_manifest.csv')", "description": "Dataset dimensions, labels, preprocessing notes and sources", "language": "SQL", "tables_used": ["report/dataset_manifest.csv"]}},
        {"id": "ranks", "label": "Per-task rank matrix", "path": "ranking_figure/results_acc_r2_rank.csv", "query": {"engine": "DuckDB", "sql": "WITH raw AS (SELECT * FROM read_csv_auto('ranking_figure/results_acc_r2_rank.csv')), long AS (UNPIVOT raw ON COLUMNS(* EXCLUDE (Model)) INTO NAME dataset VALUE rank) SELECT Model AS model, avg(rank) AS average_rank, median(rank) AS median_rank, sum(rank=1) AS wins, sum(rank<=3) AS top3, count(*) AS tasks FROM long GROUP BY Model", "description": "Cross-task summary calculated from the 22 per-task ranks", "language": "SQL", "tables_used": ["ranking_figure/results_acc_r2_rank.csv"], "metric_definitions": ["Average rank is the arithmetic mean of 22 per-task minimum-tie ranks"]}},
        {"id": "tuning", "label": "Targeted EAPCR search", "path": "report/eapcr_tuning_results.csv", "query": {"engine": "DuckDB", "sql": "SELECT * FROM read_csv_auto('report/eapcr_tuning_results.csv')", "description": "67 recorded candidate rows for BandgapReg and Coercive", "language": "SQL", "tables_used": ["report/eapcr_tuning_results.csv"]}},
    ]
    rank_rows = [{"model": x["model"], "average_rank": float(x["mean_rank"]), "median_rank": float(x["median_rank"]), "wins": x["wins"], "top3": x["top3"], "tasks": 22} for x in overall]
    manifest = {
        "version": 1, "surface": "report", "title": "科学表格数据实验复现、纠错与定向调参报告", "generatedAt": now,
        "sources": sources,
        "charts": [{"id": "average-rank", "title": "模型跨任务平均名次", "subtitle": "22 个任务；数值越低越好", "type": "horizontalBar", "intent": "comparison", "dataset": "rank_summary", "sourceId": "ranks", "encodings": {"x": {"field": "model", "type": "nominal", "label": "模型"}, "y": {"field": "average_rank", "type": "quantitative", "label": "平均名次"}, "tooltip": [{"field": "median_rank", "label": "中位名次"}, {"field": "wins", "label": "第 1 名次数"}, {"field": "top3", "label": "前 3 名次数"}]}, "layout": "full"}],
        "tables": [
            {"id": "dataset-table", "title": "数据集规模与标签", "dataset": "datasets", "sourceId": "datasets", "defaultSort": {"field": "samples", "direction": "desc"}, "density": "dense", "layout": "full", "columns": [{"field": "dataset", "label": "数据集", "type": "text"}, {"field": "task_type", "label": "任务", "type": "text"}, {"field": "samples", "label": "样本", "format": "number"}, {"field": "features", "label": "特征", "format": "number"}, {"field": "label_column", "label": "标签", "type": "text"}, {"field": "label_summary", "label": "分布/范围", "type": "text"}]},
            {"id": "rank-table", "title": "跨任务名次汇总", "dataset": "rank_summary", "sourceId": "ranks", "defaultSort": {"field": "average_rank", "direction": "asc"}, "density": "spacious", "layout": "full", "columns": [{"field": "model", "label": "模型", "type": "text"}, {"field": "average_rank", "label": "平均名次", "format": "number"}, {"field": "median_rank", "label": "中位名次", "format": "number"}, {"field": "wins", "label": "第 1 名", "format": "number"}, {"field": "top3", "label": "前 3 名", "format": "number"}]},
        ],
        "blocks": [],
    }
    for key, body in sections:
        manifest["blocks"].append({"id": key, "type": "markdown", "body": body, "layout": "full"})
        if key == "findings":
            manifest["blocks"].extend([{"id": "average-rank-block", "type": "chart", "chartId": "average-rank", "layout": "full"}, {"id": "rank-table-block", "type": "table", "tableId": "rank-table", "layout": "full"}])
        if key == "scope":
            manifest["blocks"].append({"id": "dataset-table-block", "type": "table", "tableId": "dataset-table", "layout": "full"})
    artifact = {"surface": "report", "manifest": manifest, "snapshot": {"version": 1, "generatedAt": now, "status": "ready", "datasets": {"rank_summary": rank_rows, "datasets": datasets.to_dict("records")}}, "sources": sources}
    (report_dir / "experiment_report.artifact.json").write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tracked = []
    for folder in (root / "code", root / "data", root / "results", root / "ranking_figure"):
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                tracked.append({"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    repro = {"package": "02_science_tasks", "generated_at": now, "expected": {"datasets": 22, "models": 10, "result_records": 220, "script_jobs": 132}, "environments": {"tabpfn": "/data/anaconda3/envs/tabpfn", "all_other_models": "/data/anaconda3/envs/modelspackage"}, "selected_configs": {"BandgapReg": "bins=8, embed=32, dropout=0.3, epochs=300, batch=16, lr=5e-4, kernel=5, channels=4, hidden=256, patience=50", "Coercive": "bins=5, embed=64, dropout=0.2, epochs=300, batch=32, lr=1e-3, kernel=5, channels=4, hidden=1024, patience=50"}, "files": tracked}
    (report_dir / "reproducibility_manifest.json").write_text(json.dumps(repro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote detailed report and support files to {report_dir}")


if __name__ == "__main__":
    main()
