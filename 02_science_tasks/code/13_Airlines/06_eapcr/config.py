import torch
import pandas as pd

data_path = '../../../data/13_Airlines/airlines_processed.csv'
outpath = './output'
global_bins = 5
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 32
dropout_prob = 0.3


epochs = 300
batch_size = 1024

learning_rate = 0.00003
