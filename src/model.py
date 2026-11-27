from util import get_device

import numpy as np
import torch
import torch.nn as nn

class ConstellationModel(nn.Module):
    def __init__(self, img_size, num_labels):
        super().__init__()

        self.conv_layer = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3),
            nn.BatchNorm2d(num_features=16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_size, img_size)
            in_features = self.conv_layer(dummy).numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features ,out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_labels),
            nn.Softmax(dim=1),
        )

    def forward(self, x):
        return self.classifier(self.conv_layer(x))