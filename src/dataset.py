from util import *

import torch
from torch.utils.data import Dataset
from torch.fft import fft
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
        Ifft = fft(I)
        Qfft = fft(Q)
        rms = torch.sqrt(torch.mean(I ** 2 + Q ** 2) + 1e-8)
        # I = (I - torch.mean(I)) / torch.std(I)
        # Q = (Q - torch.mean(Q)) / torch.std(Q)

        I = I / rms
        Q = Q / rms

        if self.mode == "IQ":
            I_abs = torch.abs(Ifft)
            I_ang = torch.angle(Ifft)
            Q_abs = torch.abs(Qfft)
            Q_ang = torch.angle(Qfft)
            sample_norm = torch.stack((I, Q, I_abs, I_ang, Q_abs, Q_ang), dim=0) # (6, 128)
            return torch.unsqueeze(sample_norm, dim=0), self.labels[idx, ...]

        else:
            constellation = compute_QI_constellation(I, Q, self.hist_bins)
            constellation = constellation / (torch.max(constellation) + 1e-8)
            return constellation, self.labels[idx, ...]
