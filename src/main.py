from util import get_snrs
from train import generate_test_accuracy_versus_snr

import kagglehub
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

import pickle

DEVICE = torch.device("cpu")

path = kagglehub.dataset_download("nolasthitnotomorrow/radioml2016-deepsigcom")
file_name = "RML2016.10a_dict.pkl"

file = open(path + f"/{file_name}", "rb")
data = pickle.load(file, encoding="latin1")
snrs = get_snrs(data)[-2:-1]

MODE = "IQ"
NUM_HIST_BINS = 64
BATCH_SIZE = 64
test_accuracies = generate_test_accuracy_versus_snr(snrs, data, MODE, NUM_HIST_BINS, BATCH_SIZE, DEVICE)

fig, ax = plt.subplots()
ax.plot(snrs, test_accuracies)
fig.savefig("test_accuracies.png")
