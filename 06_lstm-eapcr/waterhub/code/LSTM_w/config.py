import torch
import pandas as pd

train_data_path = '../../data/waterhub_train.csv'
test_data_path = '../../data/waterhub_test.csv'

outpath = './output'

# test_size = 0.2
window_size = 120

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

# hidden_size = 16
hidden_size = 128
dropout_prob = 0.3


epochs = 400
batch_size = 1024

learning_rate = 0.00001

