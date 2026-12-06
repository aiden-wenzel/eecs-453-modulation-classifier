import torch
import torch.nn as nn
import numpy as np

def train_model(
    train_dataloader,
    val_dataloader,
    model: nn.Module,
    loss_func: nn.Module,
    optimizer: torch.optim.Optimizer,
    device,
    num_epochs: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    train_losses = []
    val_accuracy = []
    val_loss = []
    for epoch in range(num_epochs):
        model.train()
        running_train_loss = 0.0
        num_train_batches = 0
        for batch, (X, y) in enumerate(train_dataloader):
            X = X.to(device)
            y = y.to(device)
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
                X = X.to(device)
                y = y.to(device)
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
        train_losses.append(avg_train_loss)
        val_loss.append(avg_val_loss)
        val_accuracy.append(average_batch_accuracy)
        
    return np.array(train_losses), np.array(val_loss), np.array(val_accuracy)
