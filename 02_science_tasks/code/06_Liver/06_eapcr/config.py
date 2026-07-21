import torch
import pandas as pd

data_path = '../../../data/06_Liver/liver_processed.csv'
outpath = './output'
global_bins = 5
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 32
dropout_prob = 0.5


epochs = 1000
batch_size = 64

learning_rate = 0.000003
