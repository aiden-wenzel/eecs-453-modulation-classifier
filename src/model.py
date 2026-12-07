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
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.MaxPool2d(2, stride=2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, img_size, img_size)
            in_features = self.conv_layer(dummy).numel()

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(in_features ,out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=num_labels),
        )

    def forward(self, x):
        return self.classifier(self.conv_layer(x))

# See: https://arxiv.org/pdf/1602.04105
class IQModel(nn.Module):
    def __init__(self, signal_dim):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=256, kernel_size=(1, 3)),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=80, kernel_size=(2, 3)),
            nn.BatchNorm2d(80),
            nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, signal_dim[0], signal_dim[1])
            in_features = self.conv2(self.conv1(dummy)).numel()

        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(in_features=in_features, out_features=256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features=256, out_features=128),
            nn.ReLU(),
            nn.Linear(in_features=128, out_features=11),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.dense(x)
        return x
