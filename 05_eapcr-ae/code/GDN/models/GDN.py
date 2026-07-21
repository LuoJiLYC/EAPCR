import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from util.env import get_device

from .graph_layer import GraphLayer


def get_batch_edge_index(org_edge_index, batch_num, node_num):
    edge_index = org_edge_index.clone().detach()
    edge_num = org_edge_index.shape[1]
    batch_edge_index = edge_index.repeat(1, batch_num).contiguous()
    for index in range(batch_num):
        batch_edge_index[:, index * edge_num : (index + 1) * edge_num] += (
            index * node_num
        )
    return batch_edge_index.long()


class OutLayer(nn.Module):
    def __init__(self, in_num, node_num, layer_num, inter_num=512):
        super().__init__()
        modules = []
        for index in range(layer_num):
            if index == layer_num - 1:
                modules.append(
                    nn.Linear(in_num if layer_num == 1 else inter_num, 1)
                )
            else:
                modules.extend(
                    [
                        nn.Linear(in_num if index == 0 else inter_num, inter_num),
                        nn.BatchNorm1d(inter_num),
                        nn.ReLU(),
                    ]
                )
        self.mlp = nn.ModuleList(modules)

    def forward(self, x):
        output = x
        for module in self.mlp:
            if isinstance(module, nn.BatchNorm1d):
                output = module(output.permute(0, 2, 1)).permute(0, 2, 1)
            else:
                output = module(output)
        return output


class GNNLayer(nn.Module):
    def __init__(self, in_channel, out_channel, inter_dim=0, heads=1):
        super().__init__()
        self.gnn = GraphLayer(
            in_channel,
            out_channel,
            inter_dim=inter_dim,
            heads=heads,
            concat=False,
        )
        self.bn = nn.BatchNorm1d(out_channel)

    def forward(self, x, edge_index, embedding=None, node_num=0):
        del node_num
        output, (new_edge_index, attention_weight) = self.gnn(
            x,
            edge_index,
            embedding,
            return_attention_weights=True,
        )
        self.att_weight_1 = attention_weight
        self.edge_index_1 = new_edge_index
        return F.relu(self.bn(output))


class GDN(nn.Module):
    """Official GDN model with PyTorch/PyG compatibility-only cleanups."""

    def __init__(
        self,
        edge_index_sets,
        node_num,
        dim=64,
        out_layer_inter_dim=256,
        input_dim=10,
        out_layer_num=1,
        topk=20,
    ):
        super().__init__()
        self.edge_index_sets = edge_index_sets
        self.embedding = nn.Embedding(node_num, dim)
        self.bn_outlayer_in = nn.BatchNorm1d(dim)
        self.gnn_layers = nn.ModuleList(
            [
                GNNLayer(input_dim, dim, inter_dim=2 * dim, heads=1)
                for _ in edge_index_sets
            ]
        )
        self.topk = topk
        self.learned_graph = None
        self.out_layer = OutLayer(
            dim * len(edge_index_sets),
            node_num,
            out_layer_num,
            inter_num=out_layer_inter_dim,
        )
        self.cache_edge_index_sets = [None] * len(edge_index_sets)
        self.dp = nn.Dropout(0.2)
        nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))

    def forward(self, data, org_edge_index):
        del org_edge_index
        x = data.clone().detach()
        device = data.device
        batch_num, node_num, all_feature = x.shape
        x = x.view(-1, all_feature).contiguous()

        gcn_outputs = []
        for index, edge_index in enumerate(self.edge_index_sets):
            edge_num = edge_index.shape[1]
            cached = self.cache_edge_index_sets[index]
            if cached is None or cached.shape[1] != edge_num * batch_num:
                self.cache_edge_index_sets[index] = get_batch_edge_index(
                    edge_index, batch_num, node_num
                ).to(device)

            all_embeddings = self.embedding(torch.arange(node_num, device=device))
            weights = all_embeddings.detach().clone().view(node_num, -1)
            cosine = torch.matmul(weights, weights.T)
            norms = torch.matmul(
                weights.norm(dim=-1).view(-1, 1),
                weights.norm(dim=-1).view(1, -1),
            )
            cosine = cosine / norms
            topk_indices = torch.topk(cosine, self.topk, dim=-1)[1]
            self.learned_graph = topk_indices

            gated_i = (
                torch.arange(node_num, device=device)
                .unsqueeze(1)
                .repeat(1, self.topk)
                .flatten()
                .unsqueeze(0)
            )
            gated_j = topk_indices.flatten().unsqueeze(0)
            gated_edge_index = torch.cat((gated_j, gated_i), dim=0)
            batch_gated_edge_index = get_batch_edge_index(
                gated_edge_index, batch_num, node_num
            ).to(device)
            repeated_embeddings = all_embeddings.repeat(batch_num, 1)
            gcn_outputs.append(
                self.gnn_layers[index](
                    x,
                    batch_gated_edge_index,
                    embedding=repeated_embeddings,
                )
            )

        x = torch.cat(gcn_outputs, dim=1).view(batch_num, node_num, -1)
        indexes = torch.arange(node_num, device=device)
        output = torch.mul(x, self.embedding(indexes))
        output = F.relu(self.bn_outlayer_in(output.permute(0, 2, 1)))
        output = output.permute(0, 2, 1)
        output = self.dp(output)
        return self.out_layer(output).view(-1, node_num)
