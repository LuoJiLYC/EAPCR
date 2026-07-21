import torch

seed =42

train_data_path = '../../data/Erhai_1230.csv'
test_data_path = '../../data/Erhai_1230.csv'

global_bins = 30
# custom_bins = None
ID_data_path = '../data/train_ID'
ID_test_path = '../data/test_ID'

outpath = '../../results/reproduced/eapcr_ae'

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


epochs = 2000
batch_size = 32
learning_rate = 0.00003
dropout_prob = 0.5

embed_dim = 64

encode_dim = 8


detection_round = 1
