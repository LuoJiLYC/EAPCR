import os
import torch


def _env(name, default, cast):
    value = os.getenv(name)
    return default if value is None else cast(value)


data_path = os.getenv("EAPCR_DATA_PATH", "../../../data/20_BandgapReg/05.csv")
outpath = os.getenv("EAPCR_OUTPATH", "./output")
global_bins = _env("EAPCR_GLOBAL_BINS", 8, int)
custom_bins = {}
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
seed = 42
embed_dim = _env("EAPCR_EMBED_DIM", 32, int)
dropout_prob = _env("EAPCR_DROPOUT", 0.3, float)
epochs = _env("EAPCR_EPOCHS", 300, int)
batch_size = _env("EAPCR_BATCH_SIZE", 16, int)
learning_rate = _env("EAPCR_LR", 5e-4, float)
weight_decay = _env("EAPCR_WEIGHT_DECAY", 0.0, float)
cnn_kernel_size = _env("EAPCR_KERNEL_SIZE", 5, int)
mlp_hidden = _env("EAPCR_MLP_HIDDEN", 256, int)
cnn_out_channels = _env("EAPCR_CNN_CHANNELS", 4, int)
patience = _env("EAPCR_PATIENCE", 50, int)
verbose = os.getenv("EAPCR_VERBOSE", "1") != "0"
save_plots = os.getenv("EAPCR_SAVE_PLOTS", "1") != "0"
