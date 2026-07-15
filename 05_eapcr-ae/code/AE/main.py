import numpy as np
import random
import os
from datetime import datetime
import logging
import torch
torch.autograd.set_detect_anomaly(True)
from torch.utils.data import DataLoader
import config as C
from util import *
# import id 
# from id import id_encoding_pipeline, apply_mappings_id
from model import Encoder_EAPCR, Decoder_EAPCR, AE, Decoder_MLP, Encoder_MLP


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
    # ID_data_path = C.ID_data_path
    # ID_test_path = C.ID_test_path
    global_bins = C.global_bins
    # custom_bins = C.custom_bins

    outpath = C.outpath
    epochs = C.epochs
    batch_size = C.batch_size
    learning_rate = C.learning_rate
    dropout_prob = C.dropout_prob
    embed_dim = C.embed_dim
    device = C.device

    encode_dim = C.encode_dim
    detection_round = C.detection_round

    # df_encoded, mapping = id.run_id_encoding_pipeline(
        # input_file = train_data_path,
        # output_dir = ID_data_path,
        # global_bins = global_bins,
        # custom_bins = custom_bins,
    # )


    # id.apply_id_rules_and_save(test_data_path, mapping, ID_test_path)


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
    logging.info(f'dropout probability: {dropout_prob}')


    # mappings = id_encoding_pipeline(train_data_path, outpath, n_bins=global_bins, unique_threshold=1)
    # print(mappings)
    # exit()
    # X_train, y_train = Get_Datas_CSV_all(os.path.join(outpath, f'data_id.csv'))
    X_train, y_train = Get_Datas_CSV_all(train_data_path)
    # apply_mappings_id(test_data_path, outpath, './output/id_mapping.json')
    # X_test, y_test = Get_Datas_CSV_all(os.path.join(outpath, f'data_test_id.csv'))
    X_test, y_test = X_train, y_train
    # exit()
    
    
    # X_train, y_train = Get_Datas_CSV_all(f'{ID_data_path}/data_ID.csv')
    # X_test, y_test = Get_Datas_CSV_all(f'{ID_test_path}/data_ID.csv')

    train_feature_max_list = X_train.max(axis=0).tolist()
    test_feature_max_list = X_test.max(axis=0).tolist()

    # print(X_train)
    # print(X_train.shape)
    # print(X_train.max(axis=0))
    # print(train_feature_max_list)
    # print(len(train_feature_max_list))
    # print(test_feature_max_list)
    # exit()

    train_dataset = CustomDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_dataset = CustomDataset(torch.tensor(X_test),  torch.tensor(y_test))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # unique_features = torch.unique(torch.cat((torch.tensor(X_train), torch.tensor(X_test)), dim=0))
    unique_features = torch.max(torch.cat((torch.tensor(X_train), torch.tensor(X_test)), dim=0))
    # print(unique_features)
    # exit()
    # num_embed = len(unique_features)
    num_embed = unique_features+1
    num_features = torch.tensor(X_train).shape[-1]
    # print(num_embed)
    # print(num_features)
    # exit()

    # encoder = Encoder_EAPCR(num_embed, num_features, embed_dim, dropout_prob, encode_dim, device)
    # decoder = Decoder_EAPCR(num_features, embed_dim, encoder.flat_dim, dropout_prob, encode_dim, device)
    encoder = Encoder_MLP(num_features, dropout_prob, encode_dim, device)
    decoder = Decoder_MLP(num_features, dropout_prob, encode_dim, device)
    EAPCRAE = AE( num_embed, num_features, encoder, decoder, device)

    logging.info("Model architecture:\n" + str(EAPCRAE))
    EAPCRAE.train_model(train_loader, test_loader,epochs, learning_rate, detection_round, train_feature_max_list, test_feature_max_list)
