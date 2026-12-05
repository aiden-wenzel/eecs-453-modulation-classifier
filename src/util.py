import torch
import numpy as np
import matplotlib.pyplot as plt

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

def compute_QI_constellation(I, Q, img_size, eps=1e-8):
    I = I.numpy()
    Q = Q.numpy()
    signal_power = np.sqrt(np.mean(I**2 + Q**2)) + eps
    I /= signal_power
    Q /= signal_power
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

def get_device():
    # if torch.cuda.is_available():
    #     print("Using CUDA.")
    #     return torch.device("cuda")

    # try:
    #     import torch_directml
    #     if torch_directml.is_available():
    #         print("Using directml.")
    #         return torch_directml.device()
    # except ImportError:
    #     pass

    # if torch.backends.mps.is_available():
    #     print("Using MPS.")
    #     return torch.device("mps")

    # print("No device available. CPU used instead.")
    return torch.device("cpu")