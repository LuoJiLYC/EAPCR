import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size, activation, dropout, device):
        super().__init__()
        self.device = device

        act_map = {
            "ReLU": nn.ReLU,
            "Tanh": nn.Tanh,
            "GELU": nn.GELU,
        }

        layers = []
        prev_size = input_size
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            if activation is not None:
                layers.append(act_map[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))
        self.model = nn.Sequential(*layers)
        self.to(device)

    def forward(self, x):
        return self.model(x)
