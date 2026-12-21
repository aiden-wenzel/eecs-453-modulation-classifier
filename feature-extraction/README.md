# Track A Feature Extraction

This folder implements the hand-crafted feature extraction from Track A of the proposal. Each RadioML
2016.10A example (128 complex I/Q samples) becomes a 22-number feature vector, ready for classical
models such as logistic regression, SVMs, k-NN, and random forests.

**Results in brief**

- All 220,000 examples are featurized in about 10 seconds on an M1 Pro laptop: 47 µs per example
  when batched, or 284 µs when processed one at a time.
- As a sanity check, a random forest on these 22 features reaches **81.3% test accuracy averaged over
  SNR ≥ 0 dB**, peaking at **84%** (chance is 9.1%). Logistic regression reaches 73.3% and 77%.
- Most remaining errors come from two class pairs, **QAM16/QAM64** and **WBFM/AM-DSB**. As shown in
  Section 4, the features cannot separate these pairs on 128-sample windows. This matches the
  difficulty predicted in the proposal.

## 1. How to run

The commands use the `eecs453` conda environment. `scipy` and `scikit-learn` were installed into it
for this work.

```bash
cd feature-extraction
conda run -n eecs453 python extract.py    # ~15 s: writes output/features.npz and output/timing.json
conda run -n eecs453 python evaluate.py   # ~35 s: sanity-check classifiers and figures in output/figures/
```

The dataset is downloaded automatically with `kagglehub` and cached in `~/.cache/kagglehub`.

### Files

| File | Purpose |
|---|---|
| `features.py` | The feature definitions. Pure NumPy, vectorized over a batch of examples. |
| `radioml.py` | Loads the dataset in a fixed order and builds the shared 60/20/20 split. |
| `extract.py` | Computes the features for the full dataset, measures timing, and saves the results. |
| `evaluate.py` | Sanity check: two quick classifiers, accuracy vs. SNR, confusion matrix, and plots. |
| `output/features.npz` | Features `(220000, 22)`, labels, SNRs, class names, feature names, and split indices. Git-ignored because it is 17 MB; regenerate it with `extract.py`. |
| `output/*.json` | Timing, sanity-check accuracies, and per-class feature means at 18 dB. |

### Using the features and split elsewhere

```python
import numpy as np
d = np.load("feature-extraction/output/features.npz")
X, y, snr = d["features"], d["labels"], d["snrs"]
X_train, y_train = X[d["train_idx"]], y[d["train_idx"]]
```

The split is stratified by both modulation and SNR, so every (modulation, SNR) pair is split 600/200/200.
The indices refer to the example order produced by `radioml.load_radioml()`: classes in sorted order,
then SNRs in sorted order, with 1,000 examples per pair. **Track B (the CNNs) should load data through
`load_radioml()` and reuse these same indices**, so that both tracks are evaluated on the same test set.

## 2. Preprocessing

Each example `x[n] = I[n] + jQ[n]` is converted to complex128 and then processed in two versions:

1. **`x`: scaled to unit average power.** Raw signal power in RadioML is tiny (about 7×10⁻⁵) and
   varies between examples. Without this scaling, every feature would partly measure received power,
   which says nothing about the modulation. The amplitude, phase, and frequency features use `x`.
2. **`xc`: mean removed, then scaled to unit power again.** Cumulants are defined for zero-mean
   signals, so the cumulant and spectral features use `xc`.

The DC component removed in step 2 turned out to be informative. AM-DSB and WBFM windows often
contain a large constant offset. Rather than lose it, the size of that offset is kept as its own
feature, `dc_ratio`.

## 3. The 22 features

### Amplitude (5)
Let `a = |x|`, `a_n = a / mean(a)`, and the centered amplitude `a_cn = a_n − 1`.

| Feature | Definition | What it detects |
|---|---|---|
| `gamma_max` | max over k of \|FFT(a_cn)\|² / N | Amplitude modulation. It is near zero for constant-envelope signals (PSK, FSK, FM). |
| `sigma_aa` | std(\|a_cn\|) | How much the envelope varies: QAM/PAM vs. PSK vs. FSK. |
| `kurt_a` | kurtosis of a_cn | Shape of the amplitude distribution. |
| `papr` | max(a²) / mean(a²) | Peak-to-average power ratio, which is high for multi-level amplitude signals. |
| `dc_ratio` | \|mean(x)\| / rms(x) | Carrier or DC content, which is large for AM-DSB and WBFM. |

### Phase (2)
The phase is unwrapped and its best-fit straight line is subtracted, which removes a residual carrier
frequency offset (a constant offset makes the phase grow linearly). The remainder is wrapped back
into [−π, π) to give the non-linear phase `φ_NL`. These features use only samples with `a_n > 1`,
because the phase of low-amplitude samples is mostly noise. This choice follows Azzouz and Nandi;
see reference [2] in the proposal.

| Feature | Definition | What it detects |
|---|---|---|
| `sigma_ap` | std(\|φ_NL\|) over strong samples | Absolute phase spread, which separates BPSK from higher-order PSK. |
| `sigma_dp` | std(φ_NL) over strong samples | Direct phase spread, which flags any phase modulation. |

### Frequency (3)
The instantaneous frequency is `f[n] = angle(x[n+1]·conj(x[n])) / 2π` in cycles per sample. This
form needs no phase unwrapping. `f_cn` is `f` with its mean subtracted.

| Feature | Definition | What it detects |
|---|---|---|
| `sigma_af` | std(\|f_cn\|) over strong samples | Frequency modulation (FSK, FM). |
| `std_f` | std(f_cn) | Overall frequency deviation. |
| `kurt_f` | kurtosis of f_cn | Discrete frequency levels (CPFSK/GFSK) vs. continuous ones (WBFM). |

### Spectrum (4)
These are computed on `xc`. "Normalized spectrum" means \|FFT\|² divided by its sum.

| Feature | Definition | What it detects |
|---|---|---|
| `spec_peak` | max of the normalized spectrum of xc | Narrowband vs. wideband signals. |
| `spec_flatness` | geometric mean / arithmetic mean of the spectrum | Noise-like vs. structured spectra. |
| `tone_x2` | peak of the normalized spectrum of xc² | Squaring BPSK and PAM4 removes their modulation, which produces a strong spectral line. |
| `tone_x4` | same, for xc⁴ | The same effect for QPSK. |

### Higher-order cumulants (8)
Moments are `M_pq = E[x^(p−q) · conj(x)^q]`, estimated by averaging over the 128 samples of `xc`.
They are combined into the cumulants C20, C40, C41, C42, C60, C61, C62, and C63 using the standard
moment-to-cumulant formulas (Swami and Sadler, 2000; Liu et al. [3], eq. 23). Each value is then
reported as

```
|C_pq / C21^(p/2)|^(2/p)
```

- **Dividing by C21** (the signal power) makes every feature independent of scale.
- **The 2/p root** puts 4th- and 6th-order cumulants on similar numerical scales, which helps
  distance-based and linear models. Liu et al. [3] found this form performed best among the
  normalizations they compared.
- **Why cumulants are useful:** for Gaussian noise, all cumulants above second order are zero, while
  each digital constellation has its own theoretical values.
- C21 itself is always 1 after normalization, so it is not included as a feature.

**Verification.** On synthetic, noise-free constellations (4,096 symbols each), the implementation
reproduces the textbook values to three decimal places:

| | C40 got / theory | C42 got / theory | C63 got / theory |
|---|---|---|---|
| BPSK | 1.414 / 1.414 | 1.414 / 1.414 | 2.520 / 2.520 |
| QPSK | 1.000 / 1.000 | 1.000 / 1.000 | 1.588 / 1.587 |
| 8PSK | 0.101 / 0 | 1.000 / 1.000 | 1.588 / 1.587 |
| QAM16 | 0.825 / 0.825 | 0.825 / 0.825 | 1.277 / 1.277 |
| QAM64 | 0.787 / 0.787 | 0.786 / 0.787 | 1.215 / 1.216 |

The small nonzero 8PSK C40 value is finite-sample estimation error, made larger by the square root.
Pure Gaussian noise gives similar small values (about 0.15 to 0.38), not exactly zero.

## 4. Sanity check

`evaluate.py` trains two untuned models on the training split and scores them on the test split.
The models are logistic regression (with standardized features) and a random forest (200 trees). This
is only a check that the features are informative. The full Track A model comparison, with
hyperparameter tuning on the validation split, is still to be done.

| Model | Overall | SNR ≥ 0 dB | −10 dB | −2 dB | 0 dB | 4 dB | 10 dB | 18 dB |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | 48.7% | 73.3% | 22.0% | 51.9% | 61.3% | 73.4% | 75.5% | 73.8% |
| Random forest | 52.9% | 81.3% | 19.3% | 59.9% | 70.4% | 80.2% | 84.0% | 84.0% |

"Overall" averages over all 20 SNR levels, including the levels from −20 to −12 dB where every
model is at chance. That is why it is much lower than the SNR ≥ 0 dB number.

![Accuracy vs SNR](output/figures/accuracy_vs_snr.png)

### What the confusion matrix shows

![Confusion matrix](output/figures/confusion_rf_high_snr.png)

At SNR ≥ 10 dB, BPSK, PAM4, CPFSK, GFSK, AM-SSB, and AM-DSB are classified at 92 to 100% accuracy.
The errors concentrate in three places:

- **WBFM vs. AM-DSB (51% and 92% correct).** At 18 dB both classes have a median `dc_ratio` of 1.000
  and almost zero amplitude and frequency variation. Many of their windows are essentially a bare
  carrier, probably silent stretches in the source audio. This is a known property of RadioML 2016,
  and these windows cannot be told apart by any feature, including those a CNN would learn.
- **QAM16 vs. QAM64 (56% and 65% correct).** At 18 dB their median cumulants are nearly identical
  (C40 is 0.695 vs. 0.700; C42 is 0.748 vs. 0.722). A 128-sample window contains too few symbols to
  fill out a 64-point constellation, so the statistics of the two classes overlap heavily.
- **8PSK vs. QPSK (about 10% confused each way).** The distinguishing C40 value for 8PSK is noisy
  over so few symbols.

### Measured values differ from theory

![Cumulant scatter](output/figures/cumulants_c40_c42.png)

On real RadioML data, the cumulants are smaller than their ideal values. For example, BPSK's median
C40 at 18 dB is 1.19, compared with the theoretical 1.414. The reasons are pulse shaping, multipath
fading, and timing and frequency offsets, which all blur the constellation, plus the short window.
BPSK and PAM4 still sit on a clear diagonal line, but the QAM and PSK clusters overlap. That is why
no single feature family is enough on its own.

### Feature importance

![Feature importance](output/figures/feature_importance.png)

The random forest relies on all 22 features fairly evenly. The most useful are `dc_ratio`, `C20`,
`gamma_max`, and `sigma_aa`, which separate the analog, FSK, and amplitude-modulated groups. The
higher-order cumulants rank lowest individually, but they are the only features that carry
information about the PSK/QAM order. A useful next step is to check whether a smaller subset keeps
the same accuracy, since fewer features means lower cost on an embedded device.

## 5. Cost (for the accuracy-vs-cost plot)

| Measure | Value |
|---|---|
| Features per example | 22 (stored as float32, 88 bytes) |
| Batched extraction time (NumPy, M1 Pro) | 47 µs per example |
| Single-example extraction time (median of 2,000) | 284 µs |
| Rough operation count | about 40,000 floating-point operations per example (estimate; see below) |

The single-example time is mostly NumPy's fixed overhead per function call, not arithmetic. A C
implementation on a microcontroller would scale with the operation count instead. That count is a
back-of-envelope estimate, not a measurement:

- Four length-128 FFTs, at about 5N·log₂N ≈ 4,500 operations each: about 18,000.
- Eleven moment estimates, each about 8 operations per sample: about 11,000.
- Magnitudes, angles, and standard deviations: roughly another 10,000.

Running the classifier itself is cheap by comparison. Logistic regression on 22 features needs 242
multiply-accumulates. A random forest's cost is set by tree depth, roughly 200 trees × 20 comparisons.

## 6. Known limitations and next steps

- **The dataset's FSK class is GFSK, not BFSK.** The proposal lists BFSK; it should be corrected.
- **The phase threshold `a_n > 1` is fixed.** About half the samples pass it at every SNR (46% at
  −20 dB, 52% at 18 dB), so phase and frequency spread are estimated from only about 64 samples. At
  low SNR many of those passing samples are noise peaks rather than true signal. The threshold could
  be tuned on the validation set.
- **Nothing helps below about −10 dB.** The classifiers sit at chance there. This is expected for
  hand-crafted statistics of 128 noisy samples, and it is where the CNNs may gain the most.
- **Next steps for Track A:**
  - Tune the SVM, k-NN, and gradient-boosted trees on `val_idx`.
  - Try feature subsets for lower cost.
  - Fill in the cost columns of the accuracy-vs-cost plot.
