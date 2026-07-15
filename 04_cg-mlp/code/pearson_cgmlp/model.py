import torch
import torch.nn as nn


class CGMLP(nn.Module):
    def __init__(
        self,
        feature_groups,
        classifier_hidden_layers,
        output_size,
        activation,
        dropout,
        group_hidden_size,
        group_output_size,
        device,
    ):
        super().__init__()
        self.device = device
        self.feature_groups = [torch.tensor(group, dtype=torch.long, device=device) for group in feature_groups]

        act_map = {
            "ReLU": nn.ReLU,
            "Tanh": nn.Tanh,
            "GELU": nn.GELU,
        }

        self.group_mlps = nn.ModuleList()
        for group in feature_groups:
            self.group_mlps.append(
                nn.Sequential(
                    nn.Linear(len(group), group_hidden_size),
                    act_map[activation](),
                    nn.Linear(group_hidden_size, group_output_size),
                    act_map[activation](),
                )
            )

        classifier_layers = []
        prev_size = len(feature_groups) * group_output_size
        for hidden_size in classifier_hidden_layers:
            classifier_layers.append(nn.Linear(prev_size, hidden_size))
            if activation is not None:
                classifier_layers.append(act_map[activation]())
            if dropout > 0:
                classifier_layers.append(nn.Dropout(dropout))
            prev_size = hidden_size

        classifier_layers.append(nn.Linear(prev_size, output_size))
        self.classifier = nn.Sequential(*classifier_layers)
        self.to(device)

    def forward(self, x):
        group_outputs = []
        for group, group_mlp in zip(self.feature_groups, self.group_mlps):
            group_input = x.index_select(dim=1, index=group)
            group_outputs.append(group_mlp(group_input))

        x = torch.cat(group_outputs, dim=1)
        return self.classifier(x)
