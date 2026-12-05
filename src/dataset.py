from util import compute_QI_constellation

import torch
from torch.utils.data import Dataset

class IQDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        return torch.unsqueeze(self.samples[idx, ...], dim=0), self.labels[idx, ...]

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
        constellation = compute_QI_constellation(I, Q, self.img_size)
        return constellation, self.labels[idx, ...]