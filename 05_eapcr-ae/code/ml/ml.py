import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.cluster import SpectralClustering
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from pyod.models.hbos import HBOS


# =========================================================
# 0. 参数设置：只需要改这里
# =========================================================
SEED = 42

csv_path = '../../data/Erhai_1230.csv'

# 所有输出统一放到 output 文件夹
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

output_pred_path = os.path.join(output_dir, "anomaly_detection_results.csv")
output_metric_path = os.path.join(output_dir, "class1_precision_recall_f1.csv")

target_class = 1


# =========================================================
# 1. 固定随机种子
# =========================================================
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


# =========================================================
# 2. 按你的方式读取数据
# 第1列：标签
# 第2列到最后一列：特征
# =========================================================
def Get_Datas_CSV_all(csv_path):
    df = pd.read_csv(csv_path)

    x = df.iloc[:, 1:].values
    y = df.iloc[:, 0].values

    return x, y, df


X, y_true, df = Get_Datas_CSV_all(csv_path)
y_true = y_true.astype(int)


# =========================================================
# 3. 标准化
# =========================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# =========================================================
# 4. One-Class SVM：默认超参数
# 原始输出：1=正常，-1=异常
# 转换后：0=正常，1=异常
# =========================================================
ocsvm = OneClassSVM()
ocsvm.fit(X_scaled)

df["OneClassSVM_raw_pred"] = ocsvm.predict(X_scaled)
df["OneClassSVM_pred"] = (df["OneClassSVM_raw_pred"].values == -1).astype(int)
df["OneClassSVM_score"] = ocsvm.decision_function(X_scaled)


# =========================================================
# 5. Elliptic Envelope：默认超参数 + 固定随机种子
# 原始输出：1=正常，-1=异常
# 转换后：0=正常，1=异常
# =========================================================
ee = EllipticEnvelope(random_state=SEED)
ee.fit(X_scaled)

df["EllipticEnvelope_raw_pred"] = ee.predict(X_scaled)
df["EllipticEnvelope_pred"] = (df["EllipticEnvelope_raw_pred"].values == -1).astype(int)
df["EllipticEnvelope_score"] = ee.decision_function(X_scaled)


# =========================================================
# 6. HBOS：默认超参数
# 原始输出：0=正常，1=异常
# =========================================================
hbos = HBOS()
hbos.fit(X_scaled)

df["HBOS_pred"] = hbos.predict(X_scaled).astype(int)
df["HBOS_score"] = hbos.decision_scores_


# =========================================================
# 7. Spectral Clustering：默认超参数 + 固定随机种子
# 默认 n_clusters=8
# 输出为聚类簇编号，不是0/1分类标签
# 后面根据真实标签多数投票，把簇编号映射为0/1预测标签
# =========================================================
sc = SpectralClustering(random_state=SEED)
spectral_cluster = sc.fit_predict(X_scaled)

df["SpectralCluster"] = spectral_cluster


# =========================================================
# 8. 将 Spectral Clustering 的簇编号映射为0/1预测标签
# 规则：每个簇中真实标签占多数的类别，作为该簇的预测类别
# =========================================================
def map_cluster_to_label(cluster_labels, true_labels):
    cluster_labels = np.asarray(cluster_labels)
    true_labels = np.asarray(true_labels)

    mapped_pred = np.zeros_like(true_labels)

    unique_clusters = np.unique(cluster_labels)
    cluster_mapping = {}

    for c in unique_clusters:
        idx = cluster_labels == c
        labels_in_cluster = true_labels[idx]

        unique_labels, counts = np.unique(labels_in_cluster, return_counts=True)
        majority_label = unique_labels[np.argmax(counts)]

        cluster_mapping[int(c)] = int(majority_label)
        mapped_pred[idx] = majority_label

    return mapped_pred.astype(int), cluster_mapping


spectral_pred, spectral_mapping = map_cluster_to_label(
    df["SpectralCluster"].values,
    y_true
)

df["SpectralClustering_pred"] = spectral_pred

print("Spectral Clustering 簇到标签的映射关系：")
print(spectral_mapping)


# =========================================================
# 9. 计算第1类 Precision / Recall / F1
# =========================================================
def calc_class1_metrics(y_true, y_pred, model_name):
    precision = precision_score(
        y_true,
        y_pred,
        pos_label=target_class,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        pos_label=target_class,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        pos_label=target_class,
        zero_division=0
    )

    return {
        "Model": model_name,
        "Target_Class": target_class,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    }


# =========================================================
# 10. 绘制混淆矩阵图（参考上传图片样式）
# 样式：深蓝色主对角线最深，根据数值大小渐变颜色
# 字体大、无标题、无颜色条、坐标轴标签为
# Predicted Normal/Anomaly, Actual Normal/Anomaly
# =========================================================
def plot_confusion_matrix(y_true, y_pred, model_name, save_dir):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(8, 6))

    # 使用 Blues 色图，根据数值大小自动渐变
    ax.imshow(cm, cmap="Blues", aspect="auto")

    # 在每个格子里写数字
    # 当格子颜色较深时用白字，较浅时用黑字
    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            color = "white" if value > threshold else "black"
            ax.text(
                j, i,
                str(int(value)),
                ha="center",
                va="center",
                color=color,
                fontsize=20
            )

    # 设置坐标轴
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Normal", "Predicted Anomaly"], fontsize=20)
    ax.set_yticklabels(["Actual Normal", "Actual Anomaly"], fontsize=20, rotation=90, va="center")

    # 去掉坐标轴的小刻度线
    ax.tick_params(axis="both", which="both", length=0)

    # 去掉边框
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()

    # 文件名做一下清理（去空格和特殊符号）
    safe_name = model_name.replace(" ", "_").replace("-", "_")
    save_path = os.path.join(save_dir, f"confusion_matrix_{safe_name}.png")

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return save_path


# =========================================================
# 11. 汇总每个模型的预测结果
# =========================================================
model_preds = {
    "One-Class SVM": df["OneClassSVM_pred"].values.astype(int),
    "Elliptic Envelope": df["EllipticEnvelope_pred"].values.astype(int),
    "HBOS": df["HBOS_pred"].values.astype(int),
    "Spectral Clustering": df["SpectralClustering_pred"].values.astype(int)
}


metrics_list = []
cm_fig_paths = []

for model_name, y_pred in model_preds.items():
    metrics_list.append(
        calc_class1_metrics(y_true, y_pred, model_name)
    )

    # 为每个模型绘制并保存混淆矩阵图（直接保存到 output 文件夹）
    fig_path = plot_confusion_matrix(
        y_true,
        y_pred,
        model_name,
        output_dir
    )
    cm_fig_paths.append((model_name, fig_path))


metrics_df = pd.DataFrame(metrics_list)


# =========================================================
# 12. 保存结果
# =========================================================
df.to_csv(output_pred_path, index=False, encoding="utf-8-sig")
metrics_df.to_csv(output_metric_path, index=False, encoding="utf-8-sig")


# =========================================================
# 13. 打印结果
# =========================================================
print("=" * 60)
print("第1类 Precision / Recall / F1 结果")
print("=" * 60)
print(metrics_df)

print("\n预测结果已保存到：", output_pred_path)
print("指标结果已保存到：", output_metric_path)

print("\n" + "=" * 60)
print("每个模型的混淆矩阵图片已保存到：")
print("=" * 60)
for model_name, fig_path in cm_fig_paths:
    print(f"  {model_name}: {fig_path}")