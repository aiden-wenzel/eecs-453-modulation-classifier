from util import condense_dictionary, create_labels_map, separate_features_labels, flatten_qi_channels
from model import RadioMLDataset, Model

import kagglehub
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from model import Model, train_model
import pickle

path = kagglehub.dataset_download("nolasthitnotomorrow/radioml2016-deepsigcom")
file_name = "RML2016.10a_dict.pkl"

file = open(path + f"/{file_name}", "rb")
data = pickle.load(file, encoding="latin1")

encoding_only = condense_dictionary(data)
label_to_one_hot = create_labels_map(encoding_only)
features, labels = separate_features_labels(encoding_only, label_to_one_hot)

features = flatten_qi_channels(features)

dataset = RadioMLDataset(torch.tensor(features, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32))
train_dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

num_labels = len(list(encoding_only))
feature_len = features[0, ...].size
model = Model(feature_len, num_labels)

losses = train_model(train_dataloader, 64, model, nn.MSELoss(), torch.optim.Adam(model.parameters()), num_epochs=10)

fig, ax = plt.subplots()
ax.plot(losses)
ax.set_xlabel("Epoch")
ax.set_ylabel("Average loss")
fig.savefig("loss.png")