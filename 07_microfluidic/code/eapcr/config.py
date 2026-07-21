import torch
import pandas as pd

data_path = '../../data/microfluidic.csv'
outpath = './output'
global_bins = 5
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 16
dropout_prob = 0.3


epochs = 500
batch_size = 32

learning_rate = 0.0001
