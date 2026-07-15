import os
import random
import logging
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights
import re
import json

def get_images(data_root, batch_size=32, image_size=224):
    train_dir = f"{data_root}/train"
    test_dir = f"{data_root}/test"

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True
    )

    class_names = train_dataset.classes
    return train_loader, test_loader, class_names


def build_resnet50(num_classes):
    model = resnet50(weights=ResNet50_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    
    num_params = sum(p.numel() for p in model.parameters())
    return model, num_params


def plot_confusion_matrix(conf_matrix):
    plt.figure(figsize=(8, 6))

    num_classes = conf_matrix.shape[0]  
    class_names = [str(i) for i in range(num_classes)]

    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt='d',
        cmap=plt.cm.Blues,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 20}
    )

    plt.xlabel('Predicted Labels', fontsize=20)
    plt.ylabel('True Labels', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    full_path = os.path.join(f'{outpath}', 'confusion_matrix.png')
    plt.savefig(full_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {full_path}")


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


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_test_one(model, train_loader, test_loader, device, epochs=10, lr=1, weight_decay=0):
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {
        'loss_epoch_list': [],
        'train_accuracy_list': [],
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


    for epoch in range(1, epochs+1):
        loss_epoch = train_model_one_epoch(train_loader, model, device, loss_fn, opt)
        loss_epoch = loss_epoch / len(train_loader)
        history['loss_epoch_list'].append(loss_epoch)

        train_metrics_dict = test_model_one_epoch(train_loader, model, device)
        test_metrics_dict  = test_model_one_epoch(test_loader,  model, device)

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


        print(f'Epoch:{epoch}/{epochs} | Loss:{loss_epoch:.4f} | Train_acc:{train_accuracy*100:.4f}% | Test_acc:{test_accuracy*100:.4f}% ')


    return history, test_metrics_dict



def train_model_one_epoch(train_loader, model, device, loss_fn, opt):
    model.train()
    loss_epoch = 0
    for train_x, train_y in train_loader:
        train_x = train_x.float().to(device)
        # train_x = train_x.reshape(train_x.size(0), -1)
        train_y = train_y.long().to(device)
        preds = model(train_x)
        loss_batch = loss_fn(preds, train_y)
        opt.zero_grad()
        loss_batch.backward()
        opt.step()
        loss_epoch += loss_batch.item()
    return loss_epoch 



def test_model_one_epoch(test_loader, model, device):

    epoch_test_preds = []
    epoch_test_labels = []

    model.eval()
    with torch.no_grad():
        for x_test, y_test in test_loader:
            x_test = x_test.float().to(device)
            # x_test = x_test.reshape(x_test.size(0), -1)
            y_test = y_test.long().to(device)
            outputs = model(x_test)
            probas = outputs.softmax(dim=1)
            top_prob, top_class = torch.max(probas, 1)
            
            epoch_test_preds.extend(top_class.cpu().numpy())
            epoch_test_labels.extend(y_test.cpu().numpy())
    
    test_metrics_dict = metrics_classification(epoch_test_labels, epoch_test_preds)

    return test_metrics_dict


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

    with open(f'{full_path}.json', 'w', encoding='utf-8') as f:
        f.write(s)




def calc_last10_stats(history):
    last10 = history['test_accuracy_list'][-10:]
    mean = np.mean(last10)
    std  = np.std(last10)
    print(f"Last 10 Epochs | Mean: {mean:.4f} | Std: {std:.4f}")
    return mean, std


if __name__ == "__main__":
    random.seed(42)
    seeds = [random.randint(0, 10000) for _ in range(10)]
    
    for seed in seeds:
        set_random_seed(seed)
        
        train_path = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/TF_Flowers_4level_shuffled"
        output_path = f'./output_TF_Flowers_4level_shuffled_resnet50'
        
        os.makedirs(output_path, exist_ok=True)

        batch_size = 64
        image_size = 32
        epochs = 50
        lr = 0.00003
        weight_decay = 1e-4
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"seed={seed}, device={device}")

        train_loader, test_loader, class_names = get_images(
            data_root=train_path,
            batch_size=batch_size,
            image_size=image_size
        )
        model, num_params = build_resnet50(num_classes=len(class_names))
        model.to(device)
        history, test_metrics_dict = train_test_one(model, train_loader, test_loader, device, epochs, lr, weight_decay)
        mean, std = calc_last10_stats(history)
        
        result = {
            'history'       : history,
            'test_metrics'  : test_metrics_dict,
            'last10_mean_acc' : mean,
            'last10_std_acc'  : std,
            'seed'          : seed,
            'num_params'    : num_params,
        }

        full_path = os.path.join(output_path, f'resnet50_seed{seed}')
        dump_json(result, full_path)

        train_accuracy_list = result['history']['train_accuracy_list']
        test_accuracy_list = result['history']['test_accuracy_list']
        plot_accuracy_curve(train_accuracy_list, test_accuracy_list, full_path)