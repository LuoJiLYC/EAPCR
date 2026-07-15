import config as C
import utils as U
import model as M
import json
import numpy as np
import os
from sklearn.preprocessing import StandardScaler


U.set_seed(C.seed)
train_path = C.train_path
val_path = C.val_path
test_path=C.test_path
output_path=C.output_path

mlp_config = C.mlp_config
eapcr_config = C.eapcr_config


train_xx, train_yy, label2id, feature_num, class_num = U.load_data_train(train_path)
val_xx, val_yy = U.load_data_test(val_path, label2id)
test_xx, test_yy = U.load_data_test(test_path, label2id)





for model_name, conf in mlp_config.items():
    print(model_name)

    hidden_layers = conf['hidden_layers']
    activation    = conf['activation']
    dropout       = conf['dropout']
    
    learning_rate = conf['learning_rate']
    batch_size    = conf['batch_size']
    epochs        = conf['epochs']
    patience      = conf['patience']
    warmup      = conf['warmup']
    device        = C.device

    train_x, test_x, val_x = U.preprocess_by_mode(train_xx, test_xx, val_xx, is_image=C.is_image, is_eapcr=False)
    train_loader, test_loader, val_loader = U.create_dataloader(train_x, train_yy, test_x, test_yy, val_x, val_yy, batch_size=batch_size)

    mlp, num_params, model_structure = U.build_mlp(feature_num, hidden_layers, class_num, activation, dropout, device)
    history, test_metrics_dict = U.train_test_one(train_loader, test_loader, mlp, epochs, learning_rate, val_loader, patience, warmup)
    mean, std = U.calc_last10_stats(history)


    result = {
        'history': history,
        'test_metrics'    : test_metrics_dict,
        'last10_mean_acc' : mean,
        'last10_std_acc'  : std,
        'seed'            : C.seed,
        'num_params'      : num_params,
        'mlp_structure'   : model_structure,
    }



    full_path = os.path.join(output_path, model_name)
    U.dump_json(result, full_path)
    with open(f'{full_path}_structure.txt', 'w', encoding='utf-8') as f:
        f.write(result['mlp_structure'])

    train_accuracy_list = result['history']['train_accuracy_list']
    test_accuracy_list = result['history']['test_accuracy_list']
    U.plot_accuracy_curve(train_accuracy_list, test_accuracy_list, full_path)


for model_name, conf in eapcr_config.items():
    print(model_name)
    
    embed_dim        = conf['embed_dim']
    atten_activation = conf['atten_activation']
    
    conv_channels    = conf['conv_channels']
    conv_kernel_size = conf['conv_kernel_size']
    conv_stride      = conf['conv_stride']
    conv_padding     = conf['conv_padding']
    batchnorm        = conf['batchnorm']
    cnn_activation   = conf['cnn_activation']
    pool_kernel_size = conf['pool_kernel_size']
    pool_stride      = conf['pool_stride']
    cnn_dropout      = conf['cnn_dropout']
    
    res_hidden       = conf['res_mlp_hidden']
    res_activation   = conf['res_activation']
    res_dropout      = conf['res_dropout']
    
    cls_hidden       = conf['cls_mlp_hidden']
    cls_activation   = conf['cls_activation']
    cls_dropout      = conf['cls_dropout']

    device           = C.device

    learning_rate    = conf['learning_rate']
    batch_size       = conf['batch_size']
    epochs           = conf['epochs']
    patience         = conf['patience']
    warmup           = conf['warmup']



    train_x, test_x, val_x  = U.preprocess_by_mode(train_xx, test_xx, val_xx, is_image=C.is_image, is_eapcr=True)
    train_loader, test_loader, val_loader = U.create_dataloader(train_x, train_yy, test_x, test_yy, val_x, val_yy, batch_size=batch_size)
    num_embed = int(train_x.max())+1
    
    eapcr, num_params, model_structure = U.build_eapcr(
        num_embed        = num_embed,
        num_features     = feature_num,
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


    history, test_metrics_dict = U.train_test_one(train_loader, test_loader, eapcr, epochs, learning_rate, val_loader, patience, warmup)
    mean, std = U.calc_last10_stats(history)
    
    result = {
        'history'         : history,
        'test_metrics'    : test_metrics_dict,
        'last10_mean_acc' : mean,
        'last10_std_acc'  : std,
        'seed'            : C.seed,
        'num_params'      : num_params,
        'eapcr_structure' : model_structure,
    }
    


    full_path = os.path.join(output_path, model_name)
    U.dump_json(result, full_path)
    with open(f'{full_path}_structure.txt', 'w', encoding='utf-8') as f:
        f.write(result['eapcr_structure'])

    train_accuracy_list = result['history']['train_accuracy_list']
    test_accuracy_list = result['history']['test_accuracy_list']
    U.plot_accuracy_curve(train_accuracy_list, test_accuracy_list, full_path)
