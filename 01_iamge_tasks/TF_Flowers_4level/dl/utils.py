import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
import model as M
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from sklearn.preprocessing import StandardScaler
import random
import matplotlib.pyplot as plt
import os
import re
import json

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data_train(file_path):
    data = []
    labels = []
    label_dict = {}
    feature_num = -1
    with open(file_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split('\t')
            features = list(map(float, parts[1].split(',')))
            if feature_num==-1:
                feature_num=len(features)
            label = parts[2]
            

            if label not in label_dict:
                label_dict[label] = len(label_dict)
                
            data.append(features)
            labels.append(label_dict[label])

    X = np.array(data)
    y = np.array(labels)
    class_num = len(np.unique(y))
    
    return X, y, label_dict, feature_num, class_num


def load_data_test(file_path, label_dict):
    data = []
    labels = []
    
    with open(file_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split('\t')
            features = list(map(float, parts[1].split(',')))
            label = parts[2]

            if label in label_dict:
                labels.append(label_dict[label])
            else:
                print(f"Warning: Label '{label}' not found in label_dict!")
                labels.append(-1)
            
            data.append(features)
    
    X = np.array(data)
    y = np.array(labels)
    return X, y


class CustomDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)  # 将特征转换为tensor
        self.labels = torch.tensor(labels, dtype=torch.long)  # 将标签转换为tensor

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]



def create_dataloader(train_features, train_labels, test_features, test_labels, val_features=None, val_labels=None, batch_size=32):

    train_dataset = CustomDataset(train_features, train_labels)
    test_dataset  = CustomDataset(test_features,  test_labels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    val_loader = None
    if val_features is not None and val_labels is not None:
        val_dataset = CustomDataset(val_features, val_labels)
        val_loader  = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, val_loader



def preprocess_by_mode(train_x, test_x, val_x=None, is_image:bool=False, is_eapcr:bool=True):

    if is_image and is_eapcr:
        # TODO: 图像数据 + EAPCR 模型
        unique_vals = sorted(np.unique(train_x))
        pixel_map = {v: i for i, v in enumerate(unique_vals)} # 例如 [0, 255] 或 [0, 85, 170, 255]
        remap = np.vectorize(lambda x: pixel_map[x])        # 应用映射

        train_x = remap(train_x)
        test_x  = remap(test_x)
        if val_x is not None:
            val_x = remap(val_x)

    elif is_image and not is_eapcr:
        # TODO: 图像数据 + 其他模型
        scaler = StandardScaler()
        train_x = scaler.fit_transform(train_x)
        test_x  = scaler.transform(test_x)
        if val_x is not None:
            val_x = scaler.transform(val_x)

    elif not is_image and is_eapcr:
        # TODO: 表格数据 + EAPCR 模型
        pass

    else:
        # TODO: 表格数据 + MLP 模型
        pass

    return train_x, test_x, val_x


def build_mlp(input_size, hidden_layers, output_size, activation, dropout, device):
    model = M.MLP(input_size, hidden_layers, output_size, activation, dropout, device)

    num_params = sum(p.numel() for p in model.parameters())
    model_structure = str(model) 

    return model, num_params, model_structure


def build_eapcr(num_embed, num_features, class_num, device,
                embed_dim,
                atten_activation,
                conv_channels, conv_kernel_size, conv_stride, conv_padding,
                batchnorm,
                cnn_activation,
                pool_kernel_size, pool_stride, cnn_dropout,
                res_hidden, res_activation, res_dropout,
                cls_hidden, cls_activation, cls_dropout):

    model = M.EAPCR(
        num_embed        = num_embed,
        num_features     = num_features,
        class_num        = class_num,
        device           = device,

        embed_dim        = embed_dim,

        atten_activation = atten_activation,

        conv_channels    = conv_channels,
        conv_kernel_size = conv_kernel_size,
        conv_stride      = conv_stride,
        conv_padding     = conv_padding,
        batchnorm        = batchnorm,
        cnn_activation   = cnn_activation,
        pool_kernel_size = pool_kernel_size,
        pool_stride      = pool_stride,
        cnn_dropout      = cnn_dropout,

        res_hidden       = res_hidden,
        res_activation   = res_activation,
        res_dropout      = res_dropout,

        cls_hidden       = cls_hidden,
        cls_activation   = cls_activation,
        cls_dropout      = cls_dropout,
    )

    num_params = sum(p.numel() for p in model.parameters())
    model_structure = str(model) 

    return model, num_params, model_structure


def train_test_one(train_loader, test_loader, model, epochs, lr, val_loader=None, patience=10, warmup=10):
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr)
    history = {
        'loss_epoch_list': [],
        'train_accuracy_list': [],
        'val_accuracy_list': [],
        'test_accuracy_list': [],
    }
    test_recall_per_class_list = []
    test_precision_per_class_list = []
    test_F1_per_class_list = []
    test_recall_macro_list = []
    test_precision_macro_list = []
    test_F1_macro_list = []
    test_recall_weighted_list = []
    test_precision_weighted_list = []
    test_F1_weighted_list = []

    # 早停相关变量
    best_val_accuracy = 0.0
    best_val_epoch    = 0
    counter           = 0


    for epoch in range(1, epochs+1):
        loss_epoch = train_model_one_epoch(train_loader, model, loss_fn, opt)
        loss_epoch = loss_epoch / len(train_loader)
        history['loss_epoch_list'].append(loss_epoch)

        train_metrics_dict = test_model_one_epoch(train_loader, model)

        # 验证集
        if val_loader is not None:
            val_metrics_dict = test_model_one_epoch(val_loader, model)
            val_accuracy     = val_metrics_dict['accuracy']
            history['val_accuracy_list'].append(val_accuracy)

            # 早停判断
            if patience > 0 :
                if val_accuracy > best_val_accuracy:
                    best_val_accuracy = val_accuracy
                    best_val_epoch    = epoch
                    counter           = 0
                else:
                    if epoch > warmup :
                        counter += 1

        test_metrics_dict  = test_model_one_epoch(test_loader,  model)

        train_accuracy           = train_metrics_dict['accuracy']
        test_accuracy            = test_metrics_dict['accuracy']
        test_conf_matrix         = test_metrics_dict['conf_matrix']
        test_recall_per_class    = test_metrics_dict['recall_per_class']
        test_precision_per_class = test_metrics_dict['precision_per_class']
        test_f1_per_class        = test_metrics_dict['f1_per_class']
        test_recall_macro        = test_metrics_dict['macro_recall']
        test_precision_macro     = test_metrics_dict['macro_precision']
        test_f1_macro            = test_metrics_dict['macro_f1']
        test_recall_weighted     = test_metrics_dict['weighted_recall']
        test_precision_weighted  = test_metrics_dict['weighted_precision']
        test_f1_weighted         = test_metrics_dict['weighted_f1']

        history['train_accuracy_list'].append(train_accuracy)
        history['test_accuracy_list'].append(test_accuracy)
        test_recall_per_class_list.append(test_recall_per_class)
        test_precision_per_class_list.append(test_precision_per_class)
        test_F1_per_class_list.append(test_f1_per_class)
        test_recall_macro_list.append(test_recall_macro)
        test_precision_macro_list.append(test_precision_macro)
        test_F1_macro_list.append(test_f1_macro)
        test_recall_weighted_list.append(test_recall_weighted)
        test_precision_weighted_list.append(test_precision_weighted)
        test_F1_weighted_list.append(test_f1_weighted)

        if val_loader is not None:
            print(f'Epoch:{epoch}/{epochs} | Loss:{loss_epoch:.4f} | Train_acc:{train_accuracy*100:.4f}% |'
                  f' Val_acc:{val_accuracy*100:.4f}% | Patience:{counter}/{patience} | Test_acc:{test_accuracy*100:.4f}%')
        else:
            print(f'Epoch:{epoch}/{epochs} | Loss:{loss_epoch:.4f} | Train_acc:{train_accuracy*100:.4f}% | Test_acc:{test_accuracy*100:.4f}% ')

        if val_loader is not None and patience > 0 and counter >= patience:
            print(f'Early stopping at epoch {epoch}, best val epoch: {best_val_epoch}')
            break

    return history, test_metrics_dict


def train_model_one_epoch(train_loader, model, loss_fn, opt):
    model.train()
    loss_epoch = 0
    for train_x, train_y in train_loader:
        train_x = train_x.float().to(model.device)
        # train_x = train_x.reshape(train_x.size(0), -1)
        train_y = train_y.long().to(model.device)
        preds = model(train_x)
        loss_batch = loss_fn(preds, train_y)
        opt.zero_grad()
        loss_batch.backward()
        opt.step()
        loss_epoch += loss_batch.item()
    return loss_epoch 



def test_model_one_epoch(test_loader, model):

    epoch_test_preds = []
    epoch_test_labels = []

    model.eval()
    with torch.no_grad():
        for x_test, y_test in test_loader:
            x_test = x_test.float().to(model.device)
            # x_test = x_test.reshape(x_test.size(0), -1)
            y_test = y_test.long().to(model.device)
            outputs = model(x_test)
            probas = outputs.softmax(dim=1)
            top_prob, top_class = torch.max(probas, 1)
            
            epoch_test_preds.extend(top_class.cpu().numpy())
            epoch_test_labels.extend(y_test.cpu().numpy())
    
    test_metrics_dict = metrics_classification(epoch_test_labels, epoch_test_preds)

    return test_metrics_dict



def metrics_classification(all_labels, all_preds):
    accuracy = accuracy_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)

    recall_per_class = recall_score(all_labels, all_preds, average=None, zero_division=0)
    precision_per_class = precision_score(all_labels, all_preds, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_preds, average=None, zero_division=0)

    macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    weighted_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    weighted_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    metrics_dict = {
        'accuracy': round(accuracy, 4),
        'recall_per_class': np.round(recall_per_class, 4),
        'precision_per_class': np.round(precision_per_class, 4),
        'f1_per_class': np.round(f1_per_class, 4),
        'macro_recall': round(macro_recall, 4),
        'macro_precision': round(macro_precision, 4),
        'macro_f1': round(macro_f1, 4),
        'weighted_recall': round(weighted_recall, 4),
        'weighted_precision': round(weighted_precision, 4),
        'weighted_f1': round(weighted_f1, 4),
        'conf_matrix': conf_matrix
    }

    return metrics_dict



def calc_last10_stats(history):
    last10 = history['test_accuracy_list'][-10:]
    mean = np.mean(last10)
    std  = np.std(last10)
    print(f"Last 10 Epochs | Mean: {mean:.4f} | Std: {std:.4f}")
    return mean, std


def calc_best10_stats(history):
    # 获取整个训练过程中每轮的验证集准确率
    accuracies = history['test_accuracy_list']
    
    # 获取前10个最高的准确率值
    best10 = sorted(accuracies, reverse=True)[:10]
    
    # 计算最佳10轮的均值和标准差
    mean = np.mean(best10)
    std  = np.std(best10)
    
    print(f"Best 10 Epochs | Mean: {mean:.4f} | Std: {std:.4f}")
    return mean, std


def plot_accuracy_curve(train_accuracy_list, test_accuracy_list, outpath):
    epochs = range(1, len(train_accuracy_list)+1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accuracy_list, label='Train Accuracy')
    plt.plot(epochs, test_accuracy_list, label='Test Accuracy')
    plt.title('Train and Test Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    # plt.ylim(0, 1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    

    full_path = f'{outpath}_accuracy_plot.png'
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Accuracy curve saved to: {full_path}")


def dump_json(data, full_path):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(i) for i in obj]
        else:
            return obj

    serializable = convert(data)
    s = json.dumps(serializable, indent=4)
    s = re.sub(
        r'\[\n\s+([\d\.\-e]+(?:,\n\s+[\d\.\-e]+)*)\n\s+\]',
        lambda m: '[' + ', '.join(re.findall(r'[\d\.\-e]+', m.group(0))) + ']',
        s
    )
    # full_path = os.path.join(output_path, model_name)
    with open(f'{full_path}.json', 'w', encoding='utf-8') as f:
        f.write(s)


if __name__=="__main__":
    import config as C
    
    train_path = C.train_path
    test_path = C.test_path
    
    train_x, train_y, label2id, feature_num, class_num = load_data_train(train_path)
    test_x, test_y = load_data_test(test_path, label2id)
    train_x, test_x = preprocess_by_mode(train_x, train_x, is_image=True, is_eapcr=True)

    train_loader, test_loader = create_dataloader(train_x, train_y, test_x, test_y, batch_size=64)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # mlp = build_mlp(1024, [32, 32], 10, "ReLU", device)
    
    num_embed = int(train_x.max())+1
    # print(num_embed)
    # exit()
    eapcr, num_params = build_eapcr(num_embed, 16, 0.5, device, feature_num)
    

    # train_test_one(train_loader, test_loader, mlp, 200, 0.0001)
    train_test_one(train_loader, test_loader, eapcr, 200, 0.0001)
