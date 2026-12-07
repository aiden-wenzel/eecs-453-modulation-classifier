from model import *

import torch
import numpy as np

def get_snrs(data):
    keys = list(data)
    snrs = set(())
    for i in range(len(keys)):
        snrs.add(int(keys[i][1]))
    snrs = list(snrs)
    snrs.sort()
    snrs = np.array(snrs)
    return snrs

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
