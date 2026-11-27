from util import get_device

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

DEVICE = get_device()

class RadioMLDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        return self.samples[idx, ...], self.labels[idx, ...]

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

def train_model(
    train_dataloader,
    val_dataloader,
    model: nn.Module,
    loss_func: nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int = 100,
) -> tuple[torch.Tensor, torch.Tensor]:

    losses = []
    for epoch in range(num_epochs):
        model.train()
        running_train_loss = 0.0
        num_train_batches = 0
        for batch, (X, y) in enumerate(train_dataloader):
            X = X.to(DEVICE)
            y = y.to(DEVICE)
            pred = model(X)
            loss = loss_func(pred, y)

            # Backpropagation
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            running_train_loss += loss.item()
            num_train_batches += 1

        model.eval()
        num_val_batches = 0
        running_batch_accuracy = 0.0
        running_val_loss = 0.0
        with torch.no_grad():
            for batch, (X, y) in enumerate(val_dataloader):
                X = X.to(DEVICE)
                y = y.to(DEVICE)
                pred = model(X)
                loss = loss_func(pred, y)
                running_val_loss += loss.item()
                num_val_batches += 1

                predicted_classes = torch.argmax(pred, dim=1)
                actual_classes = torch.argmax(y, dim=1)
                batch_accuracy = torch.mean(torch.eq(actual_classes, predicted_classes).float())
                running_batch_accuracy += batch_accuracy.item()

        avg_train_loss = running_train_loss / num_train_batches 
        avg_val_loss = running_val_loss / num_val_batches
        average_batch_accuracy = running_batch_accuracy / num_val_batches

        print(f"Epoch {epoch}: average train loss = {avg_train_loss}, average val loss = {avg_val_loss}, average batch accuracy = {average_batch_accuracy}")
        losses.append(avg_train_loss)
        
    return np.array(losses)
