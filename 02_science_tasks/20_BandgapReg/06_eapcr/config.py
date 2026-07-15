import torch
data_path = "../00_data/05.csv"
outpath = "./output"
global_bins = 8
custom_bins = {}
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
seed = 42
embed_dim = 32
dropout_prob = 0.3
epochs = 300
batch_size = 16
learning_rate = 5e-4
cnn_kernel_size = 5
mlp_hidden = 32
cnn_out_channels = 4
patience = 50
