from pathlib import Path

import torch


seed = 2026

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
DATA_DIR = PROJECT_DIR / "data"
TEST_DIR = DATA_DIR / "test"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_SIZES = [500, 1000, 2000, 4000, 7000, 10000]
IMAGE_SIZE = (32, 32)
CLASS_NUM = 10
FEATURE_NUM = IMAGE_SIZE[0] * IMAGE_SIZE[1]

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

eapcr_config = {
    "eapcr_1":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [7, 7,  3,  3],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0.5,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0.5,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_2":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [4, 4,  4,  4],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_3":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [5, 5,  5,  5],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_4":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [5, 5,  3,  3],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_5":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [7, 5,  5,  4],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_6":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [7, 5,  5,  5],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_7":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [9, 7,  5,  3],
        "conv_stride":      [2, 2,  1,  1],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_8":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [9, 7,  5,  4],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},

    "eapcr_9":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [9, 7,  5,  5],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},


    "eapcr_10":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [11, 7,  5,  5],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0002, "batch_size": 128, "epochs": 200},
}





