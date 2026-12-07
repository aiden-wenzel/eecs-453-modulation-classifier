from util import get_data_at_snr, condense_dictionary, create_labels_map, separate_features_labels
from model import *
from dataset import IQDataset
from torch.utils.data import DataLoader, random_split

import copy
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
    patience: int = 10,
    min_delta: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    model.to(device)
    train_losses = []
    val_accuracy = []
    val_loss = []

    best_val_loss = float("inf")
    best_model_weights = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        model.train()
        running_train_loss = 0.0
        num_train_batches = 0
        for batch, (X, y) in enumerate(train_dataloader):
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(X)
            loss = loss_func(pred, y)
            loss.backward()
            optimizer.step()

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

                # Compute metrics on CPU for DirectML safety
                pred_cpu = pred.detach().cpu()
                y_cpu = y.detach().cpu()
                predicted_classes = torch.argmax(pred_cpu, dim=1)
                actual_classes = torch.argmax(y_cpu, dim=1) if y_cpu.ndim > 1 else y_cpu.long()

                batch_accuracy = (predicted_classes == actual_classes).float().mean().item()
                running_batch_accuracy += batch_accuracy

        avg_train_loss = running_train_loss / num_train_batches
        avg_val_loss = running_val_loss / num_val_batches
        average_batch_accuracy = running_batch_accuracy / num_val_batches

        print(
            f"Epoch {epoch}: average train loss = {avg_train_loss:.4f}, "
            f"average val loss = {avg_val_loss:.4f}, "
            f"average batch accuracy = {average_batch_accuracy:.4f}"
        )
        train_losses.append(avg_train_loss)
        val_loss.append(avg_val_loss)
        val_accuracy.append(average_batch_accuracy)

        # --- Early Stopping Check ---
        if avg_val_loss < best_val_loss - min_delta:
            best_val_loss = avg_val_loss
            # Move weights to CPU before copying so DirectML tensors don't stall
            best_model_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best val loss: {best_val_loss:.4f}).")
                break

    # Restore the best weights before returning
    model.load_state_dict({k: v.to(device) for k, v in best_model_weights.items()})

    return np.array(train_losses), np.array(val_loss), np.array(val_accuracy)

def generate_test_accuracy_versus_snr(snrs, data, MODE, NUM_HIST_BINS, BATCH_SIZE, DEVICE):
    accuracies = []
    for snr in snrs:
        print(f"Starting snr = {snr}")
        data_snr = get_data_at_snr(data, snr)
        encoding_only = condense_dictionary(data_snr)
        label_to_one_hot = create_labels_map(encoding_only)
        features, labels = separate_features_labels(encoding_only, label_to_one_hot)
        features_tens = torch.tensor(features, dtype=torch.float32)
        labels_tens = torch.tensor(labels, dtype=torch.float32)
            
        dataset = IQDataset(features_tens, labels_tens, MODE, hist_bins=NUM_HIST_BINS)
        num_data_points = dataset.__len__()
        train_size = int(0.6 * num_data_points)
        val_size = int(0.2 * num_data_points)
        test_size = num_data_points - train_size - val_size
        train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])


        train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)
        test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)

        num_labels = len(list(encoding_only))
        sample_x, sample_y= dataset[0]
        label_dim = (sample_x.shape[-2], sample_x.shape[-1])
        model = IQModel(label_dim)

        if not (MODE == "IQ"):
            model = ConstellationModel(NUM_HIST_BINS, num_labels)

        train_losses, val_losses, validation_accuracy = train_model(
            train_dataloader,
            val_dataloader,
            model,
            nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters()),
            DEVICE,
            num_epochs=10
        )

        test_accuracy = test_model(model, test_dataloader)
        accuracies.append(test_accuracy)

    return np.array(accuracies)


def test_model(model, test_dataset):
    model.eval()
    running_batch_accuracy = 0.0
    num_batches = 0
    for batch, (X, y) in enumerate(test_dataset):
        pred = model(X)
        pred_class = torch.argmax(pred, dim=1)
        actual_class = torch.argmax(y, dim=1)
        batch_accuracy = torch.mean(torch.eq(actual_class, pred_class).float())
        running_batch_accuracy += batch_accuracy.item()
        num_batches += 1

    return running_batch_accuracy / num_batches
