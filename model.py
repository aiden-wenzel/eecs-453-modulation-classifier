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
    def __init__(self, num_pixels, num_labels, activation_func = nn.ReLU()):
        super().__init__()

        num_out = 600 # arbitrary to make it 600 just testing atm.
        self.stack = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3),
            nn.BatchNorm2d(num_features=16),
            activation_func,
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),
            nn.BatchNorm2d(num_features=32),
            activation_func,
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm2d(num_features=64),
            activation_func,
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Flatten(),
            nn.LazyLinear(out_features=128),
            activation_func,
            nn.Linear(in_features=128, out_features=num_labels),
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
        running_batch_accuracy = 0.0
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

            predicted_classes = torch.argmax(pred, dim=0)
            actual_classes = torch.argmax(y, dim=0)
            batch_accuracy = torch.mean(torch.eq(actual_classes, predicted_classes).float())
            running_batch_accuracy += batch_accuracy

        avg_train_loss = running_train_loss / num_train_batches 
        avg_val_loss = running_val_loss / num_val_batches
        average_batch_accuracy = running_batch_accuracy / num_val_batches

        print(f"Epoch {epoch}: average train loss = {avg_train_loss}, average val loss = {avg_val_loss}, average batch accuracy = {average_batch_accuracy}")
        losses.append(avg_train_loss)
        
    return np.array(losses)
