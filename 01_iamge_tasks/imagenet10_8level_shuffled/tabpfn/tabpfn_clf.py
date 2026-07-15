import torch
from torch.utils.data import DataLoader
import numpy as np
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import logging
import pandas as pd
from datetime import datetime
import os
import matplotlib.pyplot as plt
import seaborn as sns
from tabpfn import TabPFNClassifier
import random
import json
import re

def set_random_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_images(data_root, batch_size=32, image_size=32):
    """
    Load a grayscale image dataset organized in ImageFolder format.
    
    Args:
        data_root: Root directory of the dataset
        batch_size: Batch size
        image_size: Input image size, typically 32 for CIFAR
    
    Returns:
        train_loader, test_loader, class_names
    """
    train_dir = f"{data_root}/train"
    test_dir = f"{data_root}/test"

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.PILToTensor(),
        transforms.Lambda(lambda x: (x > 127).float())  # Binarization
    ])

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((image_size, image_size)),
        transforms.PILToTensor(),
        transforms.Lambda(lambda x: (x > 127).float())  # Binarization
    ])

    # Load datasets
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    class_names = train_dataset.classes

    return train_loader, test_loader, class_names


def load_data_train(file_path):
    data = []
    labels = []
    label_dict = {}
    feature_num=-1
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
    return X, y, label_dict,feature_num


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


def flatten_images(loader):
    """
    Flatten the images from the DataLoader into a 2D array.
    Args:
        loader: DataLoader containing images to flatten
    Returns:
        Flattened image data (numpy array)
    """
    flattened_images = []
    labels = []

    for inputs, targets in loader:
        # Flatten each image to 1D
        inputs = inputs.view(inputs.size(0), -1)  # Flatten the images (batch_size, -1)
        flattened_images.append(inputs.numpy())
        labels.append(targets.numpy())

    flattened_images = np.concatenate(flattened_images, axis=0)
    labels = np.concatenate(labels, axis=0)

    return flattened_images, labels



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


def plot_confusion_matrix(conf_matrix, save_path):
    plt.figure(figsize=(6, 6))

    num_classes = conf_matrix.shape[0]
    class_names = [str(i) for i in range(num_classes)]

    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt='d',
        cmap=plt.cm.Blues,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 20},
        cbar=False
    )

    plt.xlabel('Predicted Labels', fontsize=20)
    plt.ylabel('True Labels', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to: {save_path}")
    plt.close()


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



if __name__=='__main__':
    random.seed(42)
    seeds = [random.randint(0, 10000) for _ in range(10)]
    print("Seeds:", seeds)
    
    train_path  = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/imagenet10_8level_shuffled_train.txt"
    test_path   = "/data/luyuchao/06_EAPCR/10_dataset_shuffled/data/imagenet10_8level_shuffled_test.txt"
    output_path = f'./imagenet10_8level_shuffled'

    X_train, y_train, label2id ,feature_num= load_data_train(train_path)
    X_test, y_test = load_data_test(test_path,label2id)
    os.makedirs(output_path, exist_ok=True)
    
    # for i, seed in enumerate(seeds):
    for i, seed in enumerate(seeds[7:]):
        print('seed', seed)
        set_random_seed(seed)
        
        clf = TabPFNClassifier(device="cuda:0",ignore_pretraining_limits=True, random_state=seed)
        print(clf.device)
        clf.fit(X_train, y_train)

        pred = clf.predict(X_test)
        
        metrics = metrics_classification(y_test, pred)

        serializable = {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray):
                serializable[k] = v.tolist()
            else:
                serializable[k] = v

        full_path = os.path.join(output_path, f'tabpfn_seed{seed}')
        dump_json(serializable, full_path)