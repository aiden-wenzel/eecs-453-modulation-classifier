"""Sanity-check the extracted features with two quick classifiers and some plots.

This is not the full Track A model study; it only checks that the features carry
useful information. Run extract.py first.

Usage (from this folder):
    conda run -n eecs453 python evaluate.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path(__file__).parent / "output"
FIG_DIR = OUT_DIR / "figures"
DIGITAL = ["BPSK", "QPSK", "8PSK", "QAM16", "QAM64", "PAM4"]


def accuracy_by_snr(pred, labels, snrs):
    levels = np.unique(snrs)
    return levels, np.array([np.mean(pred[snrs == s] == labels[snrs == s]) for s in levels])


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(OUT_DIR / "features.npz")
    X, y, snrs = data["features"], data["labels"], data["snrs"]
    mods, names = list(data["mods"]), list(data["feature_names"])
    tr, te = data["train_idx"], data["test_idx"]

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0),
    }

    results, curves, preds = {}, {}, {}
    for name, model in models.items():
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        preds[name] = pred
        levels, acc = accuracy_by_snr(pred, y[te], snrs[te])
        curves[name] = acc
        results[name] = {
            "overall": float(np.mean(pred == y[te])),
            "snr_ge_0": float(np.mean(pred[snrs[te] >= 0] == y[te][snrs[te] >= 0])),
            "peak": float(acc.max()),
            "by_snr": {int(s): float(a) for s, a in zip(levels, acc)},
        }
        print(f"{name}: overall {results[name]['overall']:.3f}, "
              f"SNR>=0 {results[name]['snr_ge_0']:.3f}, peak {results[name]['peak']:.3f}")

    with open(OUT_DIR / "sanity_check.json", "w") as f:
        json.dump(results, f, indent=2)

    # Accuracy vs SNR
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, acc in curves.items():
        ax.plot(levels, acc, marker="o", label=name)
    ax.axhline(1 / len(mods), color="gray", ls="--", label="chance")
    ax.set(xlabel="SNR (dB)", ylabel="Test accuracy", title="Feature-based classifiers", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_vs_snr.png", dpi=150)
    plt.close(fig)

    # Confusion matrix at high SNR
    high = snrs[te] >= 10
    cm = confusion_matrix(y[te][high], preds["Random forest"][high], normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=mods).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title("Random forest, SNR >= 10 dB")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_rf_high_snr.png", dpi=150)
    plt.close(fig)

    # Feature importance
    importance = models["Random forest"].feature_importances_
    order = np.argsort(importance)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(np.array(names)[order], importance[order])
    ax.set(xlabel="Mean decrease in impurity", title="Random forest feature importance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)

    # Cumulant scatter for the digital constellations at 18 dB
    fig, ax = plt.subplots(figsize=(6, 5))
    c40, c42 = names.index("C40"), names.index("C42")
    for mod in DIGITAL:
        sel = (y == mods.index(mod)) & (snrs == 18)
        ax.scatter(X[sel, c42], X[sel, c40], s=4, alpha=0.4, label=mod)
    ax.set(xlabel="|C42|^(1/2)", ylabel="|C40|^(1/2)", title="Normalized cumulants at 18 dB")
    ax.legend(markerscale=4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cumulants_c40_c42.png", dpi=150)
    plt.close(fig)

    # Per-class feature means at 18 dB, for the report
    table = {mod: {n: float(X[(y == i) & (snrs == 18), j].mean()) for j, n in enumerate(names)}
             for i, mod in enumerate(mods)}
    with open(OUT_DIR / "feature_means_18db.json", "w") as f:
        json.dump(table, f, indent=2)
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
