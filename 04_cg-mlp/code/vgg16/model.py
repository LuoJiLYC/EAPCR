import torch.nn as nn
from torchvision.models import VGG16_Weights, vgg16


class PretrainedVGG16(nn.Module):
    def __init__(self, output_size, device):
        super().__init__()
        self.device = device
        self.model = vgg16(weights=VGG16_Weights.DEFAULT)
        in_features = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Linear(in_features, output_size)
        self.to(device)

    def forward(self, x):
        return self.model(x)
