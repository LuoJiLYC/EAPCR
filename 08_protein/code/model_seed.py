import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generate_T import Generator_matrix


class DrugProteinInteractionModel(nn.Module):
    def __init__(self, embedding_dim=192, filter_num=128):
        super().__init__()
        self.drug_conv1 = nn.Conv1d(embedding_dim, filter_num, 4)
        self.drug_conv2 = nn.Conv1d(filter_num, filter_num * 2, 6)
        self.drug_conv3 = nn.Conv1d(filter_num * 2, filter_num * 3, 8)
        self.protein_conv1 = nn.Conv1d(embedding_dim, filter_num, 4)
        self.protein_conv2 = nn.Conv1d(filter_num, filter_num * 2, 8)
        self.protein_conv3 = nn.Conv1d(filter_num * 2, filter_num * 3, 12)
        self.attention_weight = nn.Linear(filter_num * 3, filter_num * 3)
        self.fc1 = nn.Linear(filter_num * 3 * 2, 1024)
        self.output = nn.Linear(512, 1)

    def forward(self, smi_tensor, pro_tensor):
        smi = F.relu(self.drug_conv1(smi_tensor.permute(0, 2, 1)))
        smi = F.relu(self.drug_conv2(smi))
        smi = F.relu(self.drug_conv3(smi))
        pro = F.relu(self.protein_conv1(pro_tensor.permute(0, 2, 1)))
        pro = F.relu(self.protein_conv2(pro))
        pro = F.relu(self.protein_conv3(pro))

        atten1 = F.relu(self.attention_weight(smi.permute(0, 2, 1)))
        atten2 = F.relu(self.attention_weight(pro.permute(0, 2, 1)))
        alpha = torch.tanh(torch.bmm(atten1, atten2.permute(0, 2, 1)))
        drug_feature = smi * torch.tanh(torch.sum(alpha, dim=2)).unsqueeze(1)
        protein_feature = pro * torch.tanh(torch.sum(alpha, dim=1)).unsqueeze(1)
        drug_feature = F.max_pool1d(
            drug_feature, drug_feature.shape[2]
        ).squeeze(2)
        protein_feature = F.max_pool1d(
            protein_feature, protein_feature.shape[2]
        ).squeeze(2)
        logit = F.leaky_relu(
            self.fc1(torch.cat([drug_feature, protein_feature], dim=1))
        )
        return drug_feature, protein_feature, logit


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.attention = nn.MultiheadAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        attn_out, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.mlp(x))


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()
        self.num_heads = num_heads
        self.embedding_dim = embedding_dim
        assert embedding_dim % num_heads == 0
        self.q_linear = nn.Linear(hidden_dim, embedding_dim)
        self.k_linear = nn.Linear(hidden_dim, embedding_dim)
        self.v_linear = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, q, k, v):
        batch_size = q.size(0)
        head_dim = self.embedding_dim // self.num_heads
        q = self.q_linear(q).view(
            batch_size, -1, self.num_heads, head_dim
        ).transpose(1, 2)
        k = self.k_linear(k).view(
            batch_size, -1, self.num_heads, head_dim
        ).transpose(1, 2)
        v = self.v_linear(v).view(
            batch_size, -1, self.num_heads, head_dim
        ).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
        output = torch.matmul(F.softmax(scores, dim=-1), v)
        return output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.embedding_dim
        )


class EAPCR(nn.Module):
    def __init__(self, dropout_prob=0.4, use_permutation=True):
        super().__init__()
        hidden_dim = 192
        dim = 128
        num_heads = 4
        num_layers = 6
        patch_size = 9
        patch_out_size = dim * (85 // patch_size) * (1200 // patch_size)
        self.use_permutation = use_permutation

        if use_permutation:
            t_z = Generator_matrix(85, 5, 17)
            t_y = Generator_matrix(1200, 20, 60)
            self.register_buffer(
                "T_z", torch.tensor(np.asarray(t_z), dtype=torch.float32)
            )
            self.register_buffer(
                "T_y", torch.tensor(np.asarray(t_y), dtype=torch.float32)
            )

        self.embedding1_1 = nn.Embedding(22, hidden_dim)
        self.embedding1_2 = nn.Embedding(25, hidden_dim)
        self.multihead_layers = nn.ModuleList(
            [MultiHeadAttention(1200, 10, hidden_dim) for _ in range(8)]
        )
        self.relu = nn.Tanh()
        self.attentionDTA = DrugProteinInteractionModel(
            embedding_dim=hidden_dim, filter_num=128
        )
        self.weight = nn.Parameter(torch.tensor(0.5))

        self.embedding_orig = nn.Conv2d(
            1, dim, kernel_size=patch_size, stride=patch_size
        )
        self.blocks_orig = nn.ModuleList(
            [SwinTransformerBlock(dim, num_heads) for _ in range(num_layers)]
        )
        self.fc_orig = nn.Linear(patch_out_size, 1024)
        self.relu_orig = nn.ReLU()

        if use_permutation:
            self.embedding = nn.Conv2d(
                1, dim, kernel_size=patch_size, stride=patch_size
            )
            self.blocks = nn.ModuleList(
                [SwinTransformerBlock(dim, num_heads) for _ in range(num_layers)]
            )
            self.fc = nn.Linear(patch_out_size, 1024)
            self.relu1 = nn.ReLU()
            self.fc_merge = nn.Linear(2048, 1024)
            self.relu_merge = nn.ReLU()

        self.fc_1 = nn.Linear(2048, 1024)
        self.relu2 = nn.ReLU()
        self.dro = nn.Dropout(p=dropout_prob)
        self.fc_2 = nn.Linear(1024, 1)

    @staticmethod
    def encode_image(matrix, embedding, blocks, fc, activation):
        encoded = embedding(matrix)
        batch, channels, height, width = encoded.shape
        encoded = encoded.permute(0, 2, 3, 1).reshape(
            batch, height * width, channels
        )
        for block in blocks:
            encoded = block(encoded)
        return activation(fc(encoded.reshape(batch, -1)))

    def forward(self, x1, x2):
        x1_embedded = self.embedding1_1(x1)
        x2_embedded = self.embedding1_2(x2)
        _, _, logit = self.attentionDTA(x2_embedded, x1_embedded)

        # The first seven independent layers were dead in the original loop.
        attention = self.multihead_layers[-1](
            x2_embedded, x1_embedded, x1_embedded
        )
        x_orig = self.encode_image(
            self.relu(attention).unsqueeze(1),
            self.embedding_orig,
            self.blocks_orig,
            self.fc_orig,
            self.relu_orig,
        )

        if self.use_permutation:
            permuted = torch.matmul(self.T_z, attention)
            permuted = torch.matmul(self.T_y, permuted.transpose(-2, -1))
            x_perm = self.encode_image(
                self.relu(permuted).unsqueeze(1),
                self.embedding,
                self.blocks,
                self.fc,
                self.relu1,
            )
            x_swin = self.relu_merge(
                self.fc_merge(torch.cat([x_orig, x_perm], dim=1))
            )
        else:
            x_swin = x_orig

        output = self.relu2(self.fc_1(torch.cat([x_swin, logit], dim=1)))
        return self.fc_2(self.dro(output))
