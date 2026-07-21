import torch
import pandas as pd

data_path = '../../../data/16_Bike/bike_processed.csv'
outpath = './output'
global_bins = 30
custom_bins = {}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

seed = 42

embed_dim = 32
dropout_prob = 0.1


epochs = 400
batch_size = 1024

learning_rate = 0.0005
