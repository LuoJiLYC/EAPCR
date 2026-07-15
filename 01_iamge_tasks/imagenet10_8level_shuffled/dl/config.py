import torch
import os

seed = 2026


train_path  = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/imagenet10_8level_shuffled_train.txt"
val_path    = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/imagenet10_8level_shuffled_val.txt"
test_path   = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/imagenet10_8level_shuffled_test.txt"
is_image    = True
output_path = "./imagenet10_8level_shuffled"


os.makedirs(output_path, exist_ok=True)
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")




mlp_config={
    "mlp_1":{"hidden_layers":[32], "activation":"ReLU", "dropout":0.3, 
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_2":{"hidden_layers":[128], "activation":"ReLU", "dropout":0.3, 
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_3":{"hidden_layers":[128,128], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_4":{"hidden_layers":[256,256], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_5":{"hidden_layers":[256,256,256], "activation":"ReLU", "dropout":0.5, 
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_6":{"hidden_layers":[256,512,256], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_7":{"hidden_layers":[256,512,512,256], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_8":{"hidden_layers":[512,512,512,512], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

    "mlp_9":{"hidden_layers":[32,128,128,32], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},

   "mlp_10":{"hidden_layers":[128,128,128,128], "activation":"ReLU", "dropout":0.5,
             "learning_rate":0.00001, "batch_size":64, "epochs":300, "patience":10, "warmup":100},
}



eapcr_config = {
    "eapcr_1":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [3, 3,  3,  3],
        "conv_stride":      [2, 2,  1,  1],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

    "eapcr_4":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [7, 7,  5,  5],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

    "eapcr_7":{
        "embed_dim": 16,
        
        "atten_activation": "Tanh",
        
        "conv_channels":    [4, 8, 16, 16],
        "conv_kernel_size": [9, 9,  5,  5],
        "conv_stride":      [2, 2,  2,  2],
        "conv_padding":     [1, 1,  1,  1],
        "batchnorm": None,
        "cnn_activation": "ReLU",
        "pool_kernel_size": 2,
        "pool_stride": 2,
        "cnn_dropout": 0,
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},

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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},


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
        
        "res_mlp_hidden": [32],
        "res_activation": "ReLU",
        "res_dropout": 0.5,
        
        "cls_mlp_hidden": [],
        "cls_activation": None,
        "cls_dropout": 0,

        "learning_rate": 0.0001, "batch_size": 64, "epochs": 200, "patience":10, "warmup":50},
}

