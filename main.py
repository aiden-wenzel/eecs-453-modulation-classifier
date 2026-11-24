from util import condense_dictionary, create_labels_map, separate_features_labels
from model import RadioMLDataset, Model

import kagglehub
import torch

from torch.utils.data import DataLoader

import pickle

path = kagglehub.dataset_download("nolasthitnotomorrow/radioml2016-deepsigcom")
file_name = "RML2016.10a_dict.pkl"

file = open(path + f"/{file_name}", "rb")
data = pickle.load(file, encoding="latin1")

encoding_only = condense_dictionary(data)
label_to_idx = create_labels_map(encoding_only)
features, labels = separate_features_labels(encoding_only, label_to_idx)

dataset = RadioMLDataset(torch.tensor(features), torch.tensor(labels))
train_dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

num_labels = len(list(encoding_only))
feature_len = features[0, ...].size
model = Model(feature_len, num_labels)

print(model(torch.tensor(features[0])))