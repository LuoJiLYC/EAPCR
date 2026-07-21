import torch
data_path = '../../../data/19_DI-Bandgap/02_direct_indirect_bandgap_cls.csv'
outpath = './output'
global_bins = 5
custom_bins = {}
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
seed = 42
embed_dim = 32
dropout_prob = 0.3
epochs = 500
batch_size = 256
learning_rate = 0.0001
cnn_kernel_size = 5
