from util import compute_QI_constellation

import torch
from torch.utils.data import Dataset
import numpy as np

class IQDataset(Dataset):
    def __init__(self, samples: torch.Tensor, labels: torch.Tensor, mode: str, hist_bins=64):
        self.samples = samples
        self.labels = labels
        self.mode = mode
        self.hist_bins = hist_bins

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        I = self.samples[idx, 0, :]
        Q = self.samples[idx, 1, :]
        # I = (I - torch.mean(I)) / torch.std(I)
        # Q = (Q - torch.mean(Q)) / torch.std(Q)

        I = (I - torch.min(I))/ (torch.max(I) - torch.min(I) + 1e-8)
        Q = (Q - torch.min(Q))/ (torch.max(Q) - torch.min(Q) + 1e-8)

        assert 0.0 <= torch.min(I) and torch.max(I) <= 1.0

        if self.mode == "IQ":
            sample_norm = torch.stack((I, Q), dim=0) # (2, 128)
            return torch.unsqueeze(sample_norm, dim=0), self.labels[idx, ...]

        else:
            constellation = compute_QI_constellation(I, Q, self.hist_bins)
            constellation = constellation / (torch.max(constellation) + 1e-8)
            return constellation, self.labels[idx, ...]
