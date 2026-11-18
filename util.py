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