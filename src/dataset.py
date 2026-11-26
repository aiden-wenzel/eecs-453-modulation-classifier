import torch
from torch.utils.data import Dataset

class RadioMLDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor):
        self.samples = samples
        self.labels = labels

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        return self.samples[idx, ...], self.labels[idx, ...]