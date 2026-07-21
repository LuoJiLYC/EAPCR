import torch
import pandas as pd

data_path = '../../../data/11_BreastC/breastc_processed.csv'
outpath = './output'
global_bins = 3
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 16
dropout_prob = 0.5


epochs = 2000
batch_size = 32

learning_rate = 0.00003
