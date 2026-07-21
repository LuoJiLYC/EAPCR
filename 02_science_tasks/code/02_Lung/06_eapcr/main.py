from util import CustomDataset, Get_Datas_CSV, Get_Datas_CSV_all, Get_Datas_CSV_all_SMOTE, MultiSourceDataset, plot_confusion_matrix_overall, metrics_classification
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
from sklearn.model_selection import KFold, StratifiedKFold
from id import run_id_pipeline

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

    global_bins = C.global_bins
    custom_bins = C.custom_bins
    data_path = C.data_path
    outpath = C.outpath
    device = C.device
    epochs = C.epochs
    batch_size = C.batch_size
    learning_rate = C.learning_rate

    embed_dim = C.embed_dim
    dropout_prob = C.dropout_prob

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


    result = run_id_pipeline(data_path, os.path.join(outpath, f'ID_{global_bins}'), global_bins, custom_bins)
    # X_all, y_all = Get_Datas_CSV_all_SMOTE(csv_path=os.path.join(outpath, f'ID_{global_bins}', 'data_ID.csv'), random_state=42)
    X_all, y_all = Get_Datas_CSV_all(csv_path=os.path.join(outpath, f'ID_{global_bins}', 'data_ID.csv'))
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_y_test = []
    all_predictions = []
    
    total_conf_matrix = np.zeros((len(np.unique(y_all)), len(np.unique(y_all))), dtype=int)

    acc_flods = []
    recall_class_folds = []
    precision_class_folds = []
    f1_class_folds = []

    recall_macro_folds = []
    precision_macro_folds = []
    f1_macro_folds = []

    recall_weighted_folds = []
    precision_weighted_folds = []
    f1_weighted_folds = []

    for fold, (train_idx, test_idx) in enumerate(kf.split(X_all, y_all), start=1):

        X_train, X_test = X_all[train_idx], X_all[test_idx]
        y_train, y_test = y_all[train_idx], y_all[test_idx]
        train_dataset = CustomDataset(torch.tensor(X_train), torch.tensor(y_train))
        test_dataset = CustomDataset(torch.tensor(X_test),  torch.tensor(y_test))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        unique_features = torch.unique(torch.cat((torch.tensor(X_train), torch.tensor(X_test)), dim=0))
        num_embed = len(unique_features)
        num_features = torch.tensor(X_train).shape[-1]
        model = EAPCR(num_embed, embed_dim, dropout_prob, device, num_features)
        if fold == 1 :
            logging.info("Model structure：\n" + str(model))
            total_params = sum(p.numel() for p in model.parameters())
            print(f"Total number of parameters: {total_params}")
            logging.info(f'Total number of parameters: {total_params}')
        acc_last, recall_per_class_last, precision_per_class_last, F1_per_class_last, recall_macro_last, precision_macro_last, F1_macro_last, recall_weighted_last, precision_weighted_last, F1_weighted_last, test_conf_matrix, test_preds, test_labels = model.train_model(train_loader, test_loader, epochs=epochs, lr=learning_rate, k=fold)

        print(f'accuracy: {acc_last:.4f}')
        logging.info(f'fold {fold}')
        logging.info(f'accuracy: {acc_last:.4f}')
        
        print("Per-class Recall:   ", np.round(recall_per_class_last, 4))
        logging.info("Per-class Recall:    %s", np.round(recall_per_class_last, 4))
        print("Per-class Precision:", np.round(precision_per_class_last, 4))
        logging.info("Per-class Precision: %s", np.round(precision_per_class_last, 4))
        print("Per-class F1:       ", np.round(F1_per_class_last, 4))
        logging.info("Per-class F1:        %s", np.round(F1_per_class_last, 4))            
        
        print("macro Recall:   ", np.round(recall_macro_last, 4))            
        logging.info("macro Recall:    %s", np.round(recall_macro_last, 4))            
        print("macro Precision:", np.round(precision_macro_last, 4))            
        logging.info("macro Precision: %s", np.round(precision_macro_last, 4))            
        print("macro F1:       ", np.round(F1_macro_last, 4))            
        logging.info("macro F1:        %s", np.round(F1_macro_last, 4))            

        print("weighted Recall:   ", np.round(recall_weighted_last, 4))            
        logging.info("weighted Recall:    %s", np.round(recall_weighted_last, 4))            
        print("weighted Precision:", np.round(precision_weighted_last, 4))            
        logging.info("weighted Precision: %s", np.round(precision_weighted_last, 4))            
        print("weighted F1:       ", np.round(F1_weighted_last, 4))            
        logging.info("weighted F1:        %s", np.round(F1_weighted_last, 4))            

        all_y_test.extend(test_labels)
        all_predictions.extend(test_preds)
        total_conf_matrix += test_conf_matrix

        acc_flods.append(acc_last)
        recall_class_folds.append(recall_per_class_last)
        precision_class_folds.append(precision_per_class_last)
        f1_class_folds.append(F1_per_class_last)

        recall_macro_folds.append(recall_macro_last)
        precision_macro_folds.append(precision_macro_last)
        f1_macro_folds.append(F1_macro_last)

        recall_weighted_folds.append(recall_weighted_last)
        precision_weighted_folds.append(precision_weighted_last)
        f1_weighted_folds.append(F1_weighted_last)

    print("\n========= Cross-validation Averages =========")
    logging.info("========= Cross-validation Averages =========")

    all_accuracy = float(np.mean(acc_flods))
    all_recall_per_class = np.mean(np.asarray(recall_class_folds), axis=0)
    all_precision_per_class = np.mean(np.asarray(precision_class_folds), axis=0)
    all_f1_per_class = np.mean(np.asarray(f1_class_folds), axis=0)
    all_macro_recall = float(np.mean(recall_macro_folds))
    all_macro_precision = float(np.mean(precision_macro_folds))
    all_macro_f1 = float(np.mean(f1_macro_folds))
    all_weighted_recall = float(np.mean(recall_weighted_folds))
    all_weighted_precision = float(np.mean(precision_weighted_folds))
    all_weighted_f1 = float(np.mean(f1_weighted_folds))

    acc_std  = np.std(acc_flods)
    recall_class_std = np.std(recall_class_folds, axis=0)
    precision_class_std = np.std(precision_class_folds, axis=0)
    f1_class_std = np.std(f1_class_folds, axis=0)
    
    recall_macro_std = np.std(recall_macro_folds, axis=0)
    precision_macro_std = np.std(precision_macro_folds, axis=0)
    f1_macro_std = np.std(f1_macro_folds, axis=0)

    recall_weighted_std = np.std(recall_weighted_folds, axis=0)
    precision_weighted_std = np.std(precision_weighted_folds, axis=0)
    f1_weighted_std = np.std(f1_weighted_folds, axis=0)

    print(f"Mean accuracy: {all_accuracy:.4f} ± {acc_std:.4f}")
    logging.info(f"Mean accuracy: {all_accuracy:.4f} ± {acc_std:.4f}")

    print("Mean Per-class Recall:   ", np.round(all_recall_per_class, 4), "±", np.round(recall_class_std, 4))
    logging.info("Mean Per-class Recall:    %s ± %s", np.round(all_recall_per_class, 4), np.round(recall_class_std, 4))
    print("Mean Per-class Precision:", np.round(all_precision_per_class, 4), "±", np.round(precision_class_std, 4))
    logging.info("Mean Per-class Precision: %s ± %s", np.round(all_precision_per_class, 4), np.round(precision_class_std, 4))
    print("Mean Per-class F1:       ", np.round(all_f1_per_class, 4), "±", np.round(f1_class_std, 4))
    logging.info("Mean Per-class F1:        %s ± %s", np.round(all_f1_per_class, 4), np.round(f1_class_std, 4))

    print(f"Mean macro recall:    {all_macro_recall:.4f} ± {recall_macro_std:.4f}")
    logging.info(f"Mean macro recall:    {all_macro_recall:.4f} ± {recall_macro_std:.4f}")
    print(f"Mean macro precision: {all_macro_precision:.4f} ± {precision_macro_std:.4f}")
    logging.info(f"Mean macro precision: {all_macro_precision:.4f} ± {precision_macro_std:.4f}")
    print(f"Mean macro f1:        {all_macro_f1:.4f} ± {f1_macro_std:.4f}")
    logging.info(f"Mean macro f1:        {all_macro_f1:.4f} ± {f1_macro_std:.4f}")

    print(f"Mean weighted recall:    {all_weighted_recall:.4f} ± {recall_weighted_std:.4f}")
    logging.info(f"Mean weighted recall:    {all_weighted_recall:.4f} ± {recall_weighted_std:.4f}")
    print(f"Mean weighted precision: {all_weighted_precision:.4f} ± {precision_weighted_std:.4f}")
    logging.info(f"Mean weighted precision: {all_weighted_precision:.4f} ± {precision_weighted_std:.4f}")
    print(f"Mean weighted f1:        {all_weighted_f1:.4f} ± {f1_weighted_std:.4f}")
    logging.info(f"Mean weighted f1:        {all_weighted_f1:.4f} ± {f1_weighted_std:.4f}")

    plot_confusion_matrix_overall(total_conf_matrix)