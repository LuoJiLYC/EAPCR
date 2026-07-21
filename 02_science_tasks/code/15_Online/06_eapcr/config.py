import torch
import pandas as pd

data_path = '../../../data/15_Online/online_processed.csv'
outpath = './output'
global_bins = 5
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 32
dropout_prob = 0.5



epochs = 100
batch_size = 256

learning_rate = 0.0001
