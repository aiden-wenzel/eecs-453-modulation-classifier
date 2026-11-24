import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torch_directml

DML = torch_directml.device()

class RadioMLDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        return self.samples[idx]

class Model(nn.Module):
    def __init__(self, feature_len, num_labels, activation_func = nn.ReLU()):
        super().__init__()

        self.stack = nn.Sequential(
            nn.Linear(in_features=feature_len, out_features=400),
            activation_func,
            nn.Linear(in_features=400, out_features=400),
            activation_func,
            nn.Linear(in_features=400, out_features=num_labels),
            nn.Softmax(dim=0)
        )

    def forward(self, x):
        x = torch.flatten(x)
        return self.stack(x)

def train_model(
    dataloader,
    model: nn.Module,
    loss_func: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:

    model.train()
    for epoch in range(num_epochs):
        for batch, (X, y) in enumerate(dataloader):
            pred = model(X)
            loss = loss_func(pred, y)

            # Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()