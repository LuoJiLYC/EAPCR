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
import json
from datetime import datetime
from sklearn.model_selection import KFold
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
    logging.info(f'global bins: {global_bins}')
    logging.info(f'embed dim: {embed_dim}')
    logging.info(f'mlp hidden: {C.mlp_hidden}')
    logging.info(f'weight decay: {C.weight_decay}')


    result = run_id_pipeline(data_path, os.path.join(outpath, f'ID_{global_bins}'), global_bins, custom_bins)
    X_all, y_all = Get_Datas_CSV_all(os.path.join(outpath, f'ID_{global_bins}', 'data_ID.csv'))
    kf = KFold(n_splits=5, shuffle=True, random_state=42)


    all_y_test = []
    all_predictions = []

    R2_fold_list = []
    MAE_fold_list = []
    MSE_fold_list = []
    RMSE_fold_list = []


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

        loss_epoch_list, R2, MAE, MSE, RMSE, test_preds, test_labels = model.train_model(train_loader, test_loader, epochs=epochs, lr=learning_rate, k=fold)
        
        logging.info(f'fold {fold}')
        print(f'R2: {R2:.4f}')
        logging.info(f'R2: {R2:.4f}')
        print(f'MAE: {MAE:.4f}')
        logging.info(f'MAE: {MAE:.4f}')
        print(f'MSE: {MSE:.4f}')
        logging.info(f'MSE: {MSE:.4f}')
        print(f'RMSE: {RMSE:.4f}')
        logging.info(f'RMSE: {RMSE:.4f}')

        all_y_test.extend(test_labels)
        all_predictions.extend(test_preds)
        R2_fold_list.append(R2)
        MAE_fold_list.append(MAE)
        MSE_fold_list.append(MSE)
        RMSE_fold_list.append(RMSE)
        
    print("\n========= Cross-validation Averages =========")
    logging.info("========= Cross-validation Averages =========")

    all_R2 = float(np.mean(R2_fold_list))
    all_MAE = float(np.mean(MAE_fold_list))
    all_MSE = float(np.mean(MSE_fold_list))
    all_RMSE = float(np.mean(RMSE_fold_list))

    R2_std  = np.std(R2_fold_list)
    MAE_std = np.std(MAE_fold_list)
    MSE_std = np.std(MSE_fold_list)
    RMSE_std = np.std(RMSE_fold_list)

    print(f"Mean R2: {all_R2:.6f} ± {R2_std:.6f}")
    logging.info(f"Mean R2: {all_R2:.6f} ± {R2_std:.6f}")

    print(f"Mean MAE: {all_MAE:.6f} ± {MAE_std:.6f}")
    logging.info(f"Mean MAE: {all_MAE:.6f} ± {MAE_std:.6f}")

    print(f"Mean MSE: {all_MSE:.6f} ± {MSE_std:.6f}")
    logging.info(f"Mean MSE: {all_MSE:.6f} ± {MSE_std:.6f}")

    print(f"Mean RMSE: {all_RMSE:.6f} ± {RMSE_std:.6f}")
    logging.info(f"Mean RMSE: {all_RMSE:.6f} ± {RMSE_std:.6f}")

    summary = {
        "dataset": "Coercive",
        "parameters": {
            "global_bins": global_bins,
            "embed_dim": embed_dim,
            "dropout_prob": dropout_prob,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "weight_decay": C.weight_decay,
            "cnn_kernel_size": C.cnn_kernel_size,
            "cnn_out_channels": C.cnn_out_channels,
            "mlp_hidden": C.mlp_hidden,
            "patience": C.patience,
            "seed": seed,
        },
        "folds": [
            {"fold": i + 1, "r2": float(R2_fold_list[i]), "mae": float(MAE_fold_list[i]),
             "mse": float(MSE_fold_list[i]), "rmse": float(RMSE_fold_list[i])}
            for i in range(len(R2_fold_list))
        ],
        "mean": {"r2": all_R2, "mae": all_MAE, "mse": all_MSE, "rmse": all_RMSE},
        "std": {"r2": float(R2_std), "mae": float(MAE_std), "mse": float(MSE_std), "rmse": float(RMSE_std)},
    }
    with open(os.path.join(outpath, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    if C.save_plots:
        overall_fig_path = os.path.join(outpath, f'overall_pred_vs_true.png')
        plot_pred_vs_true(all_y_test, all_predictions, overall_fig_path, title='Overall Prediction vs True')
