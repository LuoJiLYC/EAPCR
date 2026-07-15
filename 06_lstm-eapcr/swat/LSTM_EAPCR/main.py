from util import *
from model import  EAPCR
import torch
from torch.utils.data import DataLoader
import random
import numpy as np
import sys
import logging
import config as C
import os
from datetime import datetime

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__=='__main__':

    seed = C.seed
    set_random_seed(seed)

    train_data_path = C.train_data_path
    test_data_path = C.test_data_path
    # test_size = C.test_size
    outpath = C.outpath
    device = C.device
    epochs = C.epochs
    batch_size = C.batch_size
    learning_rate = C.learning_rate
    hidden_size = C.hidden_size
    dropout_prob = C.dropout_prob
    
    window_size = C.window_size
    
    logpath = os.path.join(outpath, 'log')
    os.makedirs(outpath, exist_ok=True)
    os.makedirs(logpath, exist_ok=True)
    log_file = os.path.join(logpath, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    logging.info(f'seed: {seed}')
    logging.info(f'epochs: {epochs}')
    logging.info(f'batch size: {batch_size}')
    logging.info(f'learning rate: {learning_rate}')
    logging.info(f'hidden size: {hidden_size}')
    logging.info(f'dropout probability: {dropout_prob}')


    train_x, train_y = Get_Datas_CSV_all(train_data_path)
    test_x, test_y = Get_Datas_CSV_all(test_data_path)
    train_time, train_y = create_dataset(train_x, train_y, window_size, stride=1)
    test_time, test_y = create_dataset(test_x, test_y, window_size, stride=1)
    
    # train_time_up, train_y_up = upsample_minority_to_ratio(train_time, train_y, target_pos_ratio=0.3, random_seed=42, shuffle=False)
    train_time_down, train_y_down = downsample_negative_to_ratio(train_time, train_y, target_pos_ratio=0.2, random_seed=42, shuffle=True)
    # test_time_down, test_y_down = downsample_negative_to_ratio(test_time, test_y, target_pos_ratio=0.5, random_seed=42, shuffle=False)


    print('train_time', train_time.shape)
    print('train_time_down', train_time_down.shape)
    print('test_time', test_time.shape)
    # print('test_time', test_y.shape)
    train_dataset = CustomDataset(torch.tensor(train_time_down), torch.tensor(train_y_down))
    test_dataset = CustomDataset(torch.tensor(test_time), torch.tensor(test_y))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    num_features = torch.tensor(train_x).shape[-1]
    model = EAPCR(hidden_size, dropout_prob, device, num_features)
    logging.info("Model structure：\n" + str(model))

    model.train_model(train_loader, test_loader, epochs=epochs, lr=learning_rate)