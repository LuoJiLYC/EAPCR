import torch
data_path = '../00_data/07.csv'
outpath = './output'
global_bins = 40
custom_bins = {}
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
seed = 42
embed_dim = 64
dropout_prob = 0.2
epochs = 300
batch_size = 16
learning_rate = 0.001
cnn_kernel_size = 3
