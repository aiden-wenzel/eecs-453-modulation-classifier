from util import compute_QI_constellation

import torch
from torch.utils.data import Dataset
import numpy as np

class IQDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        sample = self.samples[idx, ...] # (2, 128)
        sample_i = sample[0, :]
        sample_q = sample[1, :]

        sample_i = (sample_i - torch.mean(sample_i)) / torch.std(sample_i)
        sample_q = (sample_q - torch.mean(sample_q)) / torch.std(sample_q)

        sample_norm = torch.concatenate((sample_i, sample_q), dim=0)

        return sample_norm, self.labels[idx, ...]

class ConstellationDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor, img_size=32):
        self.samples = samples
        self.labels = labels
        self.img_size = img_size

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        I = self.samples[idx, 0]
        Q = self.samples[idx, 1]

        I = (I - torch.mean(I)) / torch.std(I)
        Q = (Q - torch.mean(Q)) / torch.std(Q)

        constellation = compute_QI_constellation(I, Q, self.img_size)
        constellation = constellation / (torch.max(constellation) + 1e-8)
        return constellation, self.labels[idx, ...]
