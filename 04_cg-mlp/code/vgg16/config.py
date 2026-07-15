from pathlib import Path

import torch


seed = 2026
SEEDS = [6618, 6238, 3278, 9821, 2929, 3772, 4070, 2183, 1418, 4114]

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
DATA_DIR = PROJECT_DIR / "data"
TEST_DIR = DATA_DIR / "test"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_SIZES = [500, 1000, 2000, 4000, 7000, 10000]
IMAGE_SIZE = (32, 32)
CLASS_NUM = 10

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


vgg16_config = {
    "vgg16_pretrained": {
        "learning_rate": 0.00001,
        "weight_decay": 1e-4,
        "batch_size": 64,
        "epochs": 50,
    },
}
