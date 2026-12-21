"""Loading RadioML 2016.10A in a fixed order, plus the shared train/val/test split."""

import pickle
from pathlib import Path

import numpy as np

KAGGLE_HANDLE = "nolasthitnotomorrow/radioml2016-deepsigcom"
FILE_NAME = "RML2016.10a_dict.pkl"


def dataset_path() -> Path:
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_HANDLE)) / FILE_NAME


def load_radioml(path: Path | None = None):
    """Return (iq, labels, snrs, mods).

    iq:     (220000, 2, 128) float32, rows are I and Q
    labels: (220000,) int64 index into `mods`
    snrs:   (220000,) int64 SNR in dB
    mods:   sorted list of the 11 modulation names

    Examples are ordered by (modulation, SNR) in sorted order, 1000 per pair, so
    split indices are valid for anyone who loads the data through this function.
    """
    path = path or dataset_path()
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    mods = sorted({mod for mod, _ in data})
    snr_values = sorted({snr for _, snr in data})

    iq, labels, snrs = [], [], []
    for label, mod in enumerate(mods):
        for snr in snr_values:
            block = data[(mod, snr)]
            iq.append(block)
            labels.append(np.full(len(block), label))
            snrs.append(np.full(len(block), snr))

    return (
        np.concatenate(iq).astype(np.float32),
        np.concatenate(labels).astype(np.int64),
        np.concatenate(snrs).astype(np.int64),
        mods,
    )


def stratified_split(labels, snrs, fractions=(0.6, 0.2, 0.2), seed=0):
    """Split indices 60/20/20, stratified so every (modulation, SNR) pair is
    represented in the same proportions in train, val, and test."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for label in np.unique(labels):
        for snr in np.unique(snrs):
            idx = np.flatnonzero((labels == label) & (snrs == snr))
            rng.shuffle(idx)
            n_train = int(round(fractions[0] * len(idx)))
            n_val = int(round(fractions[1] * len(idx)))
            train.append(idx[:n_train])
            val.append(idx[n_train : n_train + n_val])
            test.append(idx[n_train + n_val :])
    return np.concatenate(train), np.concatenate(val), np.concatenate(test)
