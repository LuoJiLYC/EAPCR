"""Traditional in-sample anomaly-detection baselines for the Erhai dataset."""

from pathlib import Path
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyod.models.hbos import HBOS
from sklearn.cluster import SpectralClustering
from sklearn.covariance import EllipticEnvelope
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "Erhai_1230.csv"
OUTPUT = ROOT / "results" / "reproduced" / "traditional"


def map_clusters(cluster_ids: np.ndarray, labels: np.ndarray) -> np.ndarray:
    predictions = np.zeros_like(labels, dtype=int)
    for cluster_id in np.unique(cluster_ids):
        mask = cluster_ids == cluster_id
        values, counts = np.unique(labels[mask], return_counts=True)
        predictions[mask] = int(values[np.argmax(counts)])
    return predictions


def save_confusion_matrix(labels, predictions, model_name):
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.imshow(matrix, cmap="Blues", aspect="auto")
    threshold = matrix.max() / 2
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=18,
            )
    axis.set_xticks([0, 1], ["Predicted normal", "Predicted anomaly"])
    axis.set_yticks([0, 1], ["Actual normal", "Actual anomaly"])
    fig.tight_layout()
    filename = model_name.lower().replace(" ", "_").replace("-", "_")
    fig.savefig(OUTPUT / f"confusion_matrix_{filename}.png", dpi=300)
    plt.close(fig)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(DATA)
    labels = frame.iloc[:, 0].to_numpy(dtype=int)
    features = StandardScaler().fit_transform(frame.iloc[:, 1:].to_numpy())

    one_class_svm = OneClassSVM().fit(features)
    elliptic = EllipticEnvelope(random_state=SEED).fit(features)
    hbos = HBOS().fit(features)
    spectral_ids = SpectralClustering(random_state=SEED).fit_predict(features)

    predictions = {
        "One-Class SVM": (one_class_svm.predict(features) == -1).astype(int),
        "Elliptic Envelope": (elliptic.predict(features) == -1).astype(int),
        "HBOS": hbos.predict(features).astype(int),
        "Spectral Clustering": map_clusters(spectral_ids, labels),
    }

    metrics = []
    prediction_table = pd.DataFrame({"y_true": labels})
    for model_name, model_predictions in predictions.items():
        metrics.append(
            {
                "Model": model_name,
                "Target_Class": 1,
                "Precision": precision_score(
                    labels, model_predictions, pos_label=1, zero_division=0
                ),
                "Recall": recall_score(
                    labels, model_predictions, pos_label=1, zero_division=0
                ),
                "F1": f1_score(
                    labels, model_predictions, pos_label=1, zero_division=0
                ),
            }
        )
        prediction_table[model_name] = model_predictions
        save_confusion_matrix(labels, model_predictions, model_name)

    pd.DataFrame(metrics).to_csv(OUTPUT / "metrics.csv", index=False)
    prediction_table.to_csv(OUTPUT / "predictions.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
