import torch
data_path = "../../../data/21_PV-Stab/06.csv"
outpath = "./output"
global_bins = 10
custom_bins = {}
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
seed = 42
embed_dim = 32
dropout_prob = 0.3
epochs = 500
batch_size = 32
learning_rate = 5e-4
cnn_kernel_size = 5
mlp_hidden = 64
cnn_out_channels = 8
patience = 50
