import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torch_directml
import numpy as np

DML = torch_directml.device()

class RadioMLDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        return self.samples[idx, ...], self.labels[idx, ...]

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
        return self.stack(x)

def train_model(
    train_dataloader,
    val_dataloader,
    batch_size,
    model: nn.Module,
    loss_func: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:

    model.train()
    losses = []
    for epoch in range(num_epochs):
        running_train_loss = 0.0
        running_val_loss = 0.0
        num_train_batches = 0
        num_val_batches = 0
        for batch, (X, y) in enumerate(train_dataloader):
            pred = model(X)
            loss = loss_func(pred, y)

            # Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            running_train_loss += loss.item()
            num_train_batches += 1

        for batch, (X, y) in enumerate(val_dataloader):
            pred = model(X)
            loss = loss_func(pred, y)
            running_val_loss += loss.item()
            num_val_batches += 1

        avg_train_loss = running_train_loss / num_train_batches 
        avg_val_loss = running_val_loss / num_val_batches

        print(f"Epoch {epoch}: average train loss = {avg_train_loss}, average val loss = {avg_val_loss}")
        losses.append(avg_train_loss)
        
    return np.array(losses)
