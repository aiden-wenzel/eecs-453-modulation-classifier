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

DEVICE = get_device()

path = kagglehub.dataset_download("nolasthitnotomorrow/radioml2016-deepsigcom")
file_name = "RML2016.10a_dict.pkl"

file = open(path + f"/{file_name}", "rb")
data = pickle.load(file, encoding="latin1")

top = top_snrs(data, k=2)
encoding_only = condense_dictionary(top)
label_to_one_hot = create_labels_map(encoding_only)
features, labels = separate_features_labels(encoding_only, label_to_one_hot)
features_tens = torch.tensor(features, dtype=torch.float32)
labels_tens = torch.tensor(labels, dtype=torch.float32)

MODE = "IQ"
NUM_HIST_BINS = 64

dataset = IQDataset(features_tens, labels_tens, MODE, hist_bins=NUM_HIST_BINS)
desired_val_size = 10000
train_dataset, val_dataset = random_split(dataset, [len(dataset)-desired_val_size, desired_val_size])

BATCH_SIZE = 64
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=True)

num_labels = len(list(encoding_only))
# model = ConstellationModel(NUM_HIST_BINS, num_labels).to(DEVICE)
model = IQModel(features[0, ...].shape)
model = None

if MODE == "IQ":
    model = IQModel(features[0, ...].shape)
else:
    model = ConstellationModel(NUM_HIST_BINS, num_labels).to(DEVICE)


losses = train_model(
    train_dataloader,
    val_dataloader,
    model,
    nn.CrossEntropyLoss(),
    torch.optim.Adam(model.parameters()),
    DEVICE,
    num_epochs=100
)

fig, ax = plt.subplots()
ax.plot(losses)
ax.set_xlabel("Epoch")
ax.set_ylabel("Average loss")
fig.savefig("loss.png")
