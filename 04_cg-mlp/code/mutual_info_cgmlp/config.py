from pathlib import Path

import torch


seed = 2026

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
DATA_DIR = PROJECT_DIR / "data"
TEST_DIR = DATA_DIR / "test"
RESULTS_DIR = BASE_DIR / "results"
CORRELATION_DIR = BASE_DIR / "correlation"
GROUPS_DIR = BASE_DIR / "groups"

TRAIN_SIZES = [500, 1000, 2000, 4000, 7000, 10000]
IMAGE_SIZE = (32, 32)
CLASS_NUM = 10
FEATURE_NUM = IMAGE_SIZE[0] * IMAGE_SIZE[1]

GROUP_THRESHOLD = 0.5
GROUP_CORRELATION_METHOD = "mutual_info"
GROUP_HIDDEN_SIZE = 32
GROUP_OUTPUT_SIZE = 1

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


cgmlp_config = {
    "cgmlp_1": {"classifier_hidden_layers": [32], "activation": "ReLU", "dropout": 0.3,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 100},

    "cgmlp_2": {"classifier_hidden_layers": [128], "activation": "ReLU", "dropout": 0.3,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 100},

    "cgmlp_3": {"classifier_hidden_layers": [128, 128], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 100},

    "cgmlp_4": {"classifier_hidden_layers": [256, 256], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 100},

    "cgmlp_5": {"classifier_hidden_layers": [256, 256, 256], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 100},

    "cgmlp_6": {"classifier_hidden_layers": [256, 512, 256], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 100},

    "cgmlp_7": {"classifier_hidden_layers": [256, 512, 512, 256], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 200},

    "cgmlp_8": {"classifier_hidden_layers": [512, 512, 512, 512], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 200},

    "cgmlp_9": {"classifier_hidden_layers": [32, 128, 128, 32], "activation": "ReLU", "dropout": 0.5,
                "learning_rate": 0.0003, "batch_size": 128, "epochs": 300},

    "cgmlp_10": {"classifier_hidden_layers": [64, 128, 128, 64], "activation": "ReLU", "dropout": 0.5,
                 "learning_rate": 0.0003, "batch_size": 128, "epochs": 300},
}

