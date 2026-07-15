import torch
import torch.nn as nn
import numpy as np
import math



class MLP(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size, activation, dropout, device):
        super(MLP, self).__init__()
        self.device = device

        layers = []
        for i in range(len(hidden_layers)):
            if i == 0:
                layers.append(nn.Linear(input_size, hidden_layers[i]))
            else:
                layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))
            
            if activation == "ReLU":
                layers.append(nn.ReLU())
            
            layers.append(nn.Dropout(dropout))
            
        layers.append(nn.Linear(hidden_layers[-1], output_size))
        self.model = nn.Sequential(*layers)
        self.to(device)

    def forward(self, x):
        return self.model(x)



class EAPCR(nn.Module):

    def __init__(self, num_embed, num_features, class_num, device,
                 embed_dim,
                 atten_activation,
                 conv_channels, conv_kernel_size, conv_stride, conv_padding,
                 batchnorm,
                 cnn_activation,
                 pool_kernel_size, pool_stride, cnn_dropout,
                 res_hidden, res_activation, res_dropout,
                 cls_hidden, cls_activation, cls_dropout):

        super().__init__()
        self.device = device

        T, size, l, m = EAPCR.Generator_matrix_auto(num_features)
        self.T = torch.tensor(T, dtype=torch.float32).to(self.device)

        # Embedding
        self.embedding = nn.Embedding(num_embed, embed_dim)

        # Attention 激活函数
        if atten_activation == "Tanh":
            self.atten_act = nn.Tanh()
        elif atten_activation == "ReLU":
            self.atten_act = nn.ReLU()

        # 激活函数映射
        act_map = {"ReLU": nn.ReLU, "Tanh": nn.Tanh, "GELU": nn.GELU}

        # 构建 conv / pconv
        def build_cnn(conv_channels, conv_kernel_size, conv_stride, conv_padding,
                      batchnorm, cnn_activation, pool_kernel_size, pool_stride, cnn_dropout):
            layers = []
            in_ch = 1
            for i, out_ch in enumerate(conv_channels):
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=conv_kernel_size[i], stride=conv_stride[i], padding=conv_padding[i]))
                
                if batchnorm is not None:
                    layers.append(nn.BatchNorm2d(out_ch))
                
                layers.append(act_map[cnn_activation]())
                
                layers.append(nn.MaxPool2d(kernel_size=pool_kernel_size, stride=pool_stride))
                
                if cnn_dropout > 0:
                    layers.append(nn.Dropout(cnn_dropout))
                
                in_ch = out_ch

            return nn.Sequential(*layers)

        self.conv  = build_cnn(conv_channels, conv_kernel_size, conv_stride, conv_padding,
                               batchnorm, cnn_activation, pool_kernel_size, pool_stride, cnn_dropout)
        self.pconv = build_cnn(conv_channels, conv_kernel_size, conv_stride, conv_padding,
                               batchnorm, cnn_activation, pool_kernel_size, pool_stride, cnn_dropout)

        # 计算 conv 输出维度
        dummy = torch.zeros(1, 1, num_features, num_features)
        conv_out = self.conv(dummy)
        flat_dim = conv_out.numel() * 2

        # 构建 mlp
        def build_mlp_block(in_dim, hidden_list, out_dim, activation, dropout):
            layers = []
            dims = [in_dim] + hidden_list
            for i in range(len(hidden_list)):
                layers.append(nn.Linear(dims[i], dims[i+1]))
                
                if activation is not None:
                    layers.append(act_map[activation]())
                
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                
            layers.append(nn.Linear(dims[-1], out_dim))
            
            return nn.Sequential(*layers)

        # 构建 分类器
        if len(cls_hidden) == 0:
            self.fc = nn.Linear(flat_dim, class_num)
        else:
            self.fc = build_mlp_block(flat_dim, cls_hidden, class_num, cls_activation, cls_dropout)

        # 构建 res 分支
        if len(res_hidden) == 0:
            self.res = nn.Linear(num_features, class_num)
        else:
            self.res = build_mlp_block(num_features,
                                       res_hidden, class_num,
                                       res_activation, res_dropout)

        # 融合权重
        self.weight = nn.Parameter(torch.tensor(0.0))

        self.to(self.device)

        total_params = sum(p.numel() for p in self.parameters())
        print(f"Total number of parameters: {total_params}")


    def forward(self, x):

        x = x.long()

        E = self.embedding(x)

        R = self.res(x.float())

        ET = E.transpose(1, 2)
        A = torch.matmul(E, ET)
        PA = torch.matmul(self.T, A)
        PA = torch.matmul(PA, self.T.transpose(0,1))
        A = self.atten_act(A).unsqueeze(1)
        PA = self.atten_act(PA).unsqueeze(1)


        C = self.conv(A)
        PC = self.pconv(PA)
        
        C_cat = torch.cat((C, PC), dim=1)
        C_cat = C_cat.reshape(C_cat.size(0), -1)
        C_cat = self.fc(C_cat)

        W = torch.sigmoid(self.weight)
        Output = W * C_cat + (1 - W) * R

        return Output


    @staticmethod
    def give_num(num=1024, l=32, m=32):
        a = np.array([x for x in range(num)])
        a = a.reshape((l,m))
        a = np.transpose(a,(1,0))
        a = a.reshape([-1,])
        return a


    @staticmethod
    def auto_generate_parameters(new_size):
        l = math.floor(math.sqrt(new_size))
        m = math.ceil(new_size / l)
        size = l * m
        return size, l, m


    @staticmethod
    def Generator_matrix_auto(new_size):
        size, l, m = EAPCR.auto_generate_parameters(new_size)
        num_list = EAPCR.give_num(size, l, m)
        num_list = num_list[num_list < new_size]
        M = np.zeros((new_size, new_size))
        for i in range(len(num_list)):
            num = num_list[i]
            M[i][num] = 1
        return M, size, l, m