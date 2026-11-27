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

def flatten_qi_channels(features: np.ndarray):
    tmp = []
    for i in range(features.shape[0]):
        tmp.append(features[i].flatten())

    return np.stack(tmp, axis=0)

def compute_QI_constellation(I, Q, img_size, eps=1e-8):
    signal_power = np.sqrt(np.mean(I**2 + Q**2)) + eps
    I /= signal_power
    Q /= signal_power
    H, _, _ = np.histogram2d(I, Q, bins=img_size)
    return H

def create_QI_constellations(features, img_size):
    tmp = []
    for i in range(features.shape[0]):
        I = features[i, 0, ...]
        Q = features[i, 1, ...]
        tmp.append(np.expand_dims(compute_QI_constellation(I, Q, img_size), axis=0))

    return np.stack(tmp, axis=0)

def get_device():
    if torch.cuda.is_available():
        print("Using CUDA.")
        return torch.device("cuda")

    try:
        import torch_directml
        if torch_directml.is_available():
            print("Using directml.")
            return torch_directml.device()
    except ImportError:
        pass

    if torch.backends.mps.is_available():
        print("Using MPS.")
        return torch.device("mps")

    print("No device available. CPU used instead.")
    return torch.device("cpu")

def sample_key(key, dict, num_samples):
    samples = dict[key]
    n = samples.shape[0]
    random_indicies = np.random.randint(0, n, size=num_samples)
    return samples[random_indicies, :, :]

def sample_dataset(data: dict, num_samples):
    tmp_dict = {}
    for key in data:
        sample = sample_key(key, data, num_samples)
        if (key in tmp_dict):
            tmp_dict[key] = np.append(tmp_dict[key], sample, axis=0)
        else:
            tmp_dict[key] = sample

    return tmp_dict

def generate_plots(samples: dict, path: str, transformation):
    for key in samples:
        sample = samples[key]
        n = sample.shape[0]
        for i in range(n):
            transformed_i = transformation(sample[i, 0, :])
            transformed_q = transformation(sample[i, 1, :])
            fig, ax = plt.subplots()
            if len(transformed_i.shape) == 2:
                ax.imshow(transformed_i)
            else:
                ax.plot(transformed_i)
                ax.plot(transformed_q)
            fig.savefig(path + f"/{key}_{i}.png")
            plt.close(fig)