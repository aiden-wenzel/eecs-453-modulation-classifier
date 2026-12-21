"""Compute features for all of RadioML 2016.10A and save them with the shared split.

Usage (from this folder):
    conda run -n eecs453 python extract.py
Writes output/features.npz.
"""

import json
import time
from pathlib import Path

import numpy as np

from features import FEATURE_NAMES, extract_features
from radioml import load_radioml, stratified_split

OUT_DIR = Path(__file__).parent / "output"


def time_single_example(iq: np.ndarray, repeats: int = 2000) -> float:
    """Median seconds to featurize one example at a time (embedded-style latency)."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(iq), size=repeats)
    times = []
    for i in idx:
        sample = iq[i : i + 1]
        start = time.perf_counter()
        extract_features(sample)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def main():
    OUT_DIR.mkdir(exist_ok=True)

    iq, labels, snrs, mods = load_radioml()
    print(f"Loaded {iq.shape[0]} examples, {len(mods)} classes: {mods}")

    start = time.perf_counter()
    features = extract_features(iq)
    batch_seconds = time.perf_counter() - start
    print(f"Extracted {features.shape[1]} features in {batch_seconds:.2f} s "
          f"({1e6 * batch_seconds / len(iq):.1f} us/example batched)")

    n_bad = int((~np.isfinite(features)).sum())
    if n_bad:
        raise RuntimeError(f"{n_bad} non-finite feature values")

    single_seconds = time_single_example(iq)
    print(f"Single-example latency (median): {1e6 * single_seconds:.0f} us")

    train_idx, val_idx, test_idx = stratified_split(labels, snrs)
    np.savez_compressed(
        OUT_DIR / "features.npz",
        features=features,
        labels=labels,
        snrs=snrs,
        mods=np.array(mods),
        feature_names=np.array(FEATURE_NAMES),
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )
    with open(OUT_DIR / "timing.json", "w") as f:
        json.dump(
            {
                "num_examples": len(iq),
                "num_features": features.shape[1],
                "batched_us_per_example": 1e6 * batch_seconds / len(iq),
                "single_example_median_us": 1e6 * single_seconds,
            },
            f,
            indent=2,
        )
    print(f"Saved {OUT_DIR / 'features.npz'} "
          f"(train/val/test = {len(train_idx)}/{len(val_idx)}/{len(test_idx)})")


if __name__ == "__main__":
    main()
