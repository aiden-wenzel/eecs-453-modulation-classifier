from model import *
from dataset import *
from train import *

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

def condense_dictionary(data: dict) -> dict:
    """Consolidate into dict with only modulation types."""
    tmp_dict = {}
    for encoding, snr in data:
        exists = tmp_dict.get(encoding)
        if (exists is None):
            tmp_dict[encoding] = data[(encoding, snr)]
        else:
            tmp_dict[encoding] = np.append(tmp_dict[encoding], data[(encoding, snr)], axis=0)

    return tmp_dict

def top_snrs(data: dict, k) -> dict:
    snr_set = set(())
    for _, snr in data:
        snr_set.add(int(snr))

    snr_list = list(snr_set)
    snr_list.sort(reverse=True)
    top_k_snr = snr_list[0:k]
    top_k_snr = set(top_k_snr)

    tmp_dict = {}
    for encoding, snr in data:
        if int(snr) in top_k_snr:
            tmp_dict[(encoding, snr)] = data[(encoding, snr)]

    return tmp_dict

def generate_test_accuracy_versus_snr(snrs, data, MODE, NUM_HIST_BINS, BATCH_SIZE, DEVICE):
    accuracies = []
    for snr in snrs:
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
        model = IQModel(features[0, ...].shape)

        train_losses, val_losses, validation_accuracy = train_model(
            train_dataloader,
            val_dataloader,
            model,
            nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters()),
            DEVICE,
            num_epochs=1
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
          

def get_data_at_snr(data: dict, SNR: int) -> dict:
    tmp_dict = {}
    for encoding, snr in data:
        if int(snr) == SNR:
            tmp_dict[(encoding, snr)] = data[(encoding, snr)]
    return tmp_dict
    

def create_labels_map(data: dict):
    labels_to_one_hot = {}
    keys = list(data)
    num_keys = len(keys)
    for i in range(num_keys):
        tmp_array = np.zeros(num_keys)
        tmp_array[i] = 1.0
        labels_to_one_hot[keys[i]] = tmp_array
    return labels_to_one_hot


def separate_features_labels(data: dict, label_to_idx: dict):
    features = []
    labels = []
    for key in data:
        num_samples = data[key].shape[0]
        for i in range(num_samples):
            features.append(np.array(data[key][i, ...]))
            labels.append(label_to_idx[key])
    
    features_np = np.stack(features, axis=0)
    labels_np = np.array(labels)

    return features_np, labels_np

def compute_QI_constellation(I, Q, img_size):
    I = I.numpy()
    Q = Q.numpy()
    H, _, _ = np.histogram2d(I, Q, bins=img_size)
    H = torch.tensor(H, dtype=torch.float32)
    H = torch.unsqueeze(H, dim=0)
    return H

def create_QI_constellations(features, img_size):
    tmp = []
    for i in range(features.shape[0]):
        I = features[i, 0, ...]
        Q = features[i, 1, ...]
        tmp.append(np.expand_dims(compute_QI_constellation(I, Q, img_size), axis=0))

    return np.stack(tmp, axis=0)

# def get_device():
#     # if torch.cuda.is_available():
#     #     print("Using CUDA.")
#     #     return torch.device("cuda")
#
#     # try:
#     #     import torch_directml
#     #     if torch_directml.is_available():
#     #         print("Using directml.")
#     #         return torch_directml.device()
#     # except ImportError:
#     #     pass
#
#     # if torch.backends.mps.is_available():
#     #     print("Using MPS.")
#     #     return torch.device("mps")
#
#     # print("No device available. CPU used instead.")
#     return torch.device("cpu")
