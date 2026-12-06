from util import *
from model import *
from train import *
from dataset import *

import kagglehub
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

import pickle

DEVICE = torch.device("cpu")

path = kagglehub.dataset_download("nolasthitnotomorrow/radioml2016-deepsigcom")
file_name = "RML2016.10a_dict.pkl"

file = open(path + f"/{file_name}", "rb")
data = pickle.load(file, encoding="latin1")
keys = list(data)
snrs = set(())
for i in range(len(keys)):
    snrs.add(int(keys[i][1]))
snrs = list(snrs)
snrs.sort()
snrs = np.array(snrs)

MODE = "IQ"
NUM_HIST_BINS = 64
BATCH_SIZE = 64
test_accuracies = generate_test_accuracy_versus_snr(snrs, data, MODE, NUM_HIST_BINS, BATCH_SIZE, DEVICE)

fig, ax = plt.subplots()
ax.plot(snrs, test_accuracies)
fig.savefig("test_accuracies.png")
