import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import random
import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path

from torch.utils.data import DataLoader, random_split, Subset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             confusion_matrix)

from util.env import get_device, set_device
from util.preprocess import build_loc_net, construct_data
from util.net_struct import get_feature_map, get_fc_graph_struc
from util.iostream import printsep

from datasets.TimeDataset import TimeDataset
from models.GDN import GDN
from train import train
from test import test
from evaluate import (get_err_scores, get_best_performance_data,get_val_performance_data, get_full_err_scores)


PROJECT_ROOT = Path(__file__).resolve().parents[2]




def plot_confusion_matrix(y_true, y_pred, model_name, save_dir):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(cm, cmap="Blues", aspect="auto")

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            color = "white" if value > threshold else "black"
            ax.text(j, i, str(int(value)),
                    ha="center", va="center", color=color, fontsize=20)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Normal", "Predicted Anomaly"], fontsize=20)
    ax.set_yticklabels(["Actual Normal", "Actual Anomaly"],
                       fontsize=20, rotation=90, va="center")
    ax.tick_params(axis="both", which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout()
    safe_name = model_name.replace(" ", "_").replace("-", "_")
    save_path = os.path.join(save_dir, f"confusion_matrix_{safe_name}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"混淆矩阵图已保存到：{save_path}")
    return save_path



class Main():
    def __init__(self, train_config, env_config, debug=False):

        self.train_config = train_config
        self.env_config   = env_config
        self.datestr      = None


        self.output_dir = env_config.get('output_dir', 'output')
        os.makedirs(self.output_dir, exist_ok=True)
        self.runtime_dir = tempfile.TemporaryDirectory(prefix='gdn_runtime_')

        dataset = self.env_config['dataset']


        train_orig = pd.read_csv(f'./data/{dataset}/train.csv',
                                 sep=',', index_col=0)
        test_orig  = pd.read_csv(f'./data/{dataset}/test.csv',
                                 sep=',', index_col=0)

        train_df = train_orig.copy()
        test_df  = test_orig.copy()

        if 'attack' in train_df.columns:
            train_df = train_df.drop(columns=['attack'])

        feature_map = get_feature_map(dataset)
        fc_struc    = get_fc_graph_struc(dataset)

        set_device(env_config['device'])
        self.device = get_device()

        fc_edge_index = build_loc_net(fc_struc, list(train_df.columns),
                                      feature_map=feature_map)
        fc_edge_index = torch.tensor(fc_edge_index, dtype=torch.long)

        self.feature_map = feature_map


        train_dataset_indata = construct_data(train_df, feature_map, labels=0)

        test_dataset_indata  = construct_data(test_df, feature_map,
                                              labels=test_df.attack.tolist())

        cfg = {
            'slide_win':    train_config['slide_win'],    # 1
            'slide_stride': train_config['slide_stride'], # 1
        }

        train_dataset = TimeDataset(train_dataset_indata, fc_edge_index,
                                    mode='train', config=cfg)
        test_dataset  = TimeDataset(test_dataset_indata,  fc_edge_index,
                                    mode='test',  config=cfg)


        train_dataloader, val_dataloader = self.get_loaders(
            train_dataset,
            train_config['seed'],
            train_config['batch'],
            val_ratio=train_config['val_ratio']
        )

        self.train_dataset    = train_dataset
        self.test_dataset     = test_dataset
        self.train_dataloader = train_dataloader
        self.val_dataloader   = val_dataloader
        self.test_dataloader  = DataLoader(test_dataset,
                                           batch_size=train_config['batch'],
                                           shuffle=False, num_workers=0)

        edge_index_sets = [fc_edge_index]

        self.model = GDN(
            edge_index_sets, len(feature_map),
            dim=train_config['dim'],
            input_dim=train_config['slide_win'],
            out_layer_num=train_config['out_layer_num'],
            out_layer_inter_dim=train_config['out_layer_inter_dim'],
            topk=train_config['topk']
        ).to(self.device)


    def run(self):
        if len(self.env_config['load_model_path']) > 0:
            model_save_path = self.env_config['load_model_path']
        else:
            model_save_path = self.get_save_path()[0]

            self.train_log = train(
                self.model, model_save_path,
                config=train_config,
                train_dataloader=self.train_dataloader,
                val_dataloader=self.val_dataloader,
                feature_map=self.feature_map,
                test_dataloader=self.test_dataloader,
                test_dataset=self.test_dataset,
                train_dataset=self.train_dataset,
                dataset_name=self.env_config['dataset']
            )

        self.model.load_state_dict(torch.load(model_save_path))
        best_model = self.model.to(self.device)

        # _, self.test_result = test(best_model, self.test_dataloader)
        # _, self.val_result  = test(best_model, self.val_dataloader)
        _, self.test_result = test(best_model, self.test_dataloader)
        # val_ratio=0 时 val_dataloader 为 None，用 test_dataloader 代替
        if self.val_dataloader is not None:
            _, self.val_result = test(best_model, self.val_dataloader)
        else:
            _, self.val_result = test(best_model, self.test_dataloader)


        self.get_score(self.test_result, self.val_result)


    def get_loaders(self, train_dataset, seed, batch, val_ratio=0.1):
        
        if val_ratio == 0:
            train_dataloader = DataLoader(train_dataset, batch_size=batch, shuffle=True)
            return train_dataloader, None
        
        
        dataset_len    = int(len(train_dataset))
        train_use_len  = int(dataset_len * (1 - val_ratio))
        val_use_len    = int(dataset_len * val_ratio)
        val_start_index = random.randrange(train_use_len)
        indices = torch.arange(dataset_len)

        train_sub_indices = torch.cat([
            indices[:val_start_index],
            indices[val_start_index + val_use_len:]
        ])
        val_sub_indices = indices[val_start_index:val_start_index + val_use_len]

        train_dataloader = DataLoader(Subset(train_dataset, train_sub_indices),
                                      batch_size=batch, shuffle=True)
        val_dataloader   = DataLoader(Subset(train_dataset, val_sub_indices),
                                      batch_size=batch, shuffle=False)
        return train_dataloader, val_dataloader


    def get_score(self, test_result, val_result):
        np_test_result = np.array(test_result)
        test_labels    = np_test_result[2, :, 0].tolist()

        test_scores, normal_scores = get_full_err_scores(test_result, val_result)

        top1_best_info = get_best_performance_data(test_scores, test_labels, topk=1)
        top1_val_info  = get_val_performance_data(test_scores, normal_scores,
                                                   test_labels, topk=1)

        info = (top1_best_info if self.env_config['report'] == 'best'
                else top1_val_info)

        f1_overall, pre_overall, rec_overall, auc, threshold = info

        print('\n=========================** Result **============================')
        print(f'F1 score (overall) : {f1_overall:.4f}')
        print(f'Precision (overall): {pre_overall:.4f}')
        print(f'Recall (overall)   : {rec_overall:.4f}')
        print(f'AUC                : {auc:.4f}')
        print(f'Threshold          : {threshold:.6f}')



        total_features  = test_scores.shape[0]
        topk_indices    = np.argpartition(
            test_scores,
            range(total_features - 2, total_features), axis=0
        )[-1:]
        total_topk_err  = np.sum(
            np.take_along_axis(test_scores, topk_indices, axis=0), axis=0
        )

        y_true = np.array([int(l) for l in test_labels])
        y_pred = (total_topk_err > threshold).astype(int)

        pre_c1 = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec_c1 = recall_score(   y_true, y_pred, pos_label=1, zero_division=0)
        f1_c1  = f1_score(       y_true, y_pred, pos_label=1, zero_division=0)

        print('\n---------- 第1类（异常类）指标 ----------')
        print(f'Precision : {pre_c1:.4f}')
        print(f'Recall    : {rec_c1:.4f}')
        print(f'F1        : {f1_c1:.4f}')


        metrics_df = pd.DataFrame([{
            'Model':      'GDN',
            'Target_Class': 1,
            'Precision':  round(pre_c1, 6),
            'Recall':     round(rec_c1, 6),
            'F1':         round(f1_c1,  6),
        }])
        metric_path = os.path.join(self.output_dir,
                                   'metrics.csv')
        metrics_df.to_csv(metric_path, index=False, encoding='utf-8-sig')
        print(f'\n指标已保存到：{metric_path}')


        plot_confusion_matrix(y_true, y_pred, 'GDN', self.output_dir)


        result_df = pd.DataFrame({
            'y_true':      y_true,
            'y_pred':      y_pred,
            'anomaly_score': total_topk_err,
        })
        pred_path = os.path.join(self.output_dir,
                                 'predictions.csv')
        result_df.to_csv(pred_path, index=False, encoding='utf-8-sig')
        print(f'预测结果已保存到：{pred_path}')


    def get_save_path(self, feature_name=''):
        del feature_name
        dir_path = Path(self.runtime_dir.name)
        if self.datestr is None:
            self.datestr = datetime.now().strftime('%Y%m%d_%H%M%S')

        paths = [str(dir_path / 'checkpoints' / f'best_{self.datestr}.pt')]
        for path in paths:
            Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
        return paths



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-batch',               type=int,   default=32)
    parser.add_argument('-epoch',               type=int,   default=300)
    parser.add_argument('-slide_win',           type=int,   default=1)   # ←
    parser.add_argument('-dim',                 type=int,   default=32)
    parser.add_argument('-slide_stride',        type=int,   default=1)   # ←
    parser.add_argument('-save_path_pattern',   type=str,   default='')
    parser.add_argument('-dataset',             type=str,   default='erhai')
    parser.add_argument('-device',              type=str,   default='cuda:0')
    parser.add_argument('-random_seed',         type=int,   default=42)
    parser.add_argument('-comment',             type=str,   default='')
    parser.add_argument('-out_layer_num',       type=int,   default=1)
    parser.add_argument('-out_layer_inter_dim', type=int,   default=64)
    parser.add_argument('-decay',               type=float, default=0)
    parser.add_argument('-val_ratio',           type=float, default=0.2)
    parser.add_argument('-topk',                type=int,   default=6)
    parser.add_argument('-report',              type=str,   default='best')
    parser.add_argument('-load_model_path',     type=str,   default='')
    parser.add_argument('-output_dir',          type=str,
                        default=str(PROJECT_ROOT / 'results' / 'reproduced' / 'gdn'))
    parser.add_argument('-lr',                  type=float, default=0.001)

    args = parser.parse_args()

    random.seed(args.random_seed)
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    torch.cuda.manual_seed(args.random_seed)
    torch.cuda.manual_seed_all(args.random_seed)
    if args.device == 'cpu':
        # PyG aggregation on this tiny graph can otherwise differ at the last
        # floating-point bits across thread schedules; threshold maximization
        # then moves one or two boundary samples.  Single-thread deterministic
        # execution makes the reported classification reproducible.
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(args.random_seed)

    train_config = {
        'batch':               args.batch,
        'epoch':               args.epoch,
        'slide_win':           args.slide_win,
        'dim':                 args.dim,
        'slide_stride':        args.slide_stride,
        'comment':             args.comment,
        'seed':                args.random_seed,
        'out_layer_num':       args.out_layer_num,
        'out_layer_inter_dim': args.out_layer_inter_dim,
        'decay':               args.decay,
        'val_ratio':           args.val_ratio,
        'topk':                args.topk,
        'lr':                  args.lr,
    }

    env_config = {
        'save_path':       args.save_path_pattern,
        'dataset':         args.dataset,
        'report':          args.report,
        'device':          args.device,
        'load_model_path': args.load_model_path,
        'output_dir':      args.output_dir,
    }

    main = Main(train_config, env_config)
    main.run()
