import torch
import pandas as pd

data_path = '../../../data/18_Belarus/belarus_processed.csv'
outpath = './output'
global_bins = 40
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 64
dropout_prob = 0.2


epochs = 200
batch_size = 1024

learning_rate = 0.003
