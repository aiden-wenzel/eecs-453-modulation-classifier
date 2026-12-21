"""Hand-crafted features for automatic modulation classification.

Every function is vectorized over a batch: inputs are complex arrays of shape
(num_examples, num_samples) and outputs are real arrays of shape (num_examples,).
"""

import numpy as np

# Samples whose normalized amplitude is below this are too noisy for a reliable
# phase estimate, so phase/frequency spread features ignore them (Azzouz & Nandi).
AMPLITUDE_THRESHOLD = 1.0
EPS = 1e-12

FEATURE_NAMES = [
    # amplitude
    "gamma_max",
    "sigma_aa",
    "kurt_a",
    "papr",
    "dc_ratio",
    # phase
    "sigma_ap",
    "sigma_dp",
    # frequency
    "sigma_af",
    "std_f",
    "kurt_f",
    # spectrum
    "spec_peak",
    "spec_flatness",
    "tone_x2",
    "tone_x4",
    # higher-order cumulants, normalized by C21 and root-scaled
    "C20",
    "C40",
    "C41",
    "C42",
    "C60",
    "C61",
    "C62",
    "C63",
]


def to_complex(iq: np.ndarray) -> np.ndarray:
    """(N, 2, L) real I/Q -> (N, L) complex128."""
    return iq[:, 0, :].astype(np.float64) + 1j * iq[:, 1, :].astype(np.float64)


def unit_power(x: np.ndarray) -> np.ndarray:
    return x / np.sqrt(np.mean(np.abs(x) ** 2, axis=1, keepdims=True) + EPS)


def _masked_std(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    count = mask.sum(axis=1)
    mean = np.where(mask, values, 0).sum(axis=1) / np.maximum(count, 1)
    var = np.where(mask, (values - mean[:, None]) ** 2, 0).sum(axis=1) / np.maximum(count - 1, 1)
    return np.where(count >= 2, np.sqrt(var), 0.0)


def _kurtosis(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=1, keepdims=True)
    m2 = np.mean(centered**2, axis=1)
    return np.mean(centered**4, axis=1) / (m2**2 + EPS)


def _normalized_spectrum(x: np.ndarray) -> np.ndarray:
    power = np.abs(np.fft.fft(x, axis=1)) ** 2
    return power / (power.sum(axis=1, keepdims=True) + EPS)


def amplitude_features(x: np.ndarray) -> dict:
    a = np.abs(x)
    a_n = a / (a.mean(axis=1, keepdims=True) + EPS)
    a_cn = a_n - 1.0
    n = x.shape[1]
    return {
        "gamma_max": np.max(np.abs(np.fft.fft(a_cn, axis=1)) ** 2, axis=1) / n,
        "sigma_aa": np.std(np.abs(a_cn), axis=1),
        "kurt_a": _kurtosis(a_cn),
        "papr": np.max(a**2, axis=1) / (np.mean(a**2, axis=1) + EPS),
        "dc_ratio": np.abs(x.mean(axis=1)) / np.sqrt(np.mean(a**2, axis=1) + EPS),
    }


def phase_features(x: np.ndarray) -> dict:
    a_n = np.abs(x) / (np.abs(x).mean(axis=1, keepdims=True) + EPS)
    mask = a_n > AMPLITUDE_THRESHOLD

    # Remove the linear phase trend (residual carrier offset), then wrap back
    # into [-pi, pi) to get the centered non-linear phase.
    phase = np.unwrap(np.angle(x), axis=1)
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2
    slope = (phase * t).sum(axis=1, keepdims=True) / (t**2).sum()
    centered = phase - phase.mean(axis=1, keepdims=True) - slope * t
    phi_nl = np.angle(np.exp(1j * centered))

    return {
        "sigma_ap": _masked_std(np.abs(phi_nl), mask),
        "sigma_dp": _masked_std(phi_nl, mask),
    }


def frequency_features(x: np.ndarray) -> dict:
    a_n = np.abs(x) / (np.abs(x).mean(axis=1, keepdims=True) + EPS)
    mask = (a_n[:, 1:] > AMPLITUDE_THRESHOLD) & (a_n[:, :-1] > AMPLITUDE_THRESHOLD)

    # Instantaneous frequency in cycles/sample, computed without unwrapping.
    f = np.angle(x[:, 1:] * np.conj(x[:, :-1])) / (2 * np.pi)
    f_cn = f - f.mean(axis=1, keepdims=True)

    return {
        "sigma_af": _masked_std(np.abs(f_cn), mask),
        "std_f": np.std(f_cn, axis=1),
        "kurt_f": _kurtosis(f_cn),
    }


def spectral_features(xc: np.ndarray) -> dict:
    """`xc` must be zero-mean and unit-power."""
    spectrum = _normalized_spectrum(xc)
    n = xc.shape[1]
    return {
        "spec_peak": spectrum.max(axis=1),
        "spec_flatness": np.exp(np.mean(np.log(spectrum + EPS), axis=1)) * n,
        # Squaring/raising to the 4th power collapses BPSK/PAM (x^2) and QPSK
        # (x^4) constellations onto a single point, producing a spectral tone.
        "tone_x2": _normalized_spectrum(xc**2).max(axis=1),
        "tone_x4": _normalized_spectrum(xc**4).max(axis=1),
    }


def cumulant_features(xc: np.ndarray) -> dict:
    """Normalized higher-order cumulants of a zero-mean signal.

    Returns |C_pq / C21^(p/2)|^(2/p): dividing by C21 removes the dependence on
    signal power and the 2/p root puts every order on a comparable scale.
    """
    xs = np.conj(xc)
    mag2 = np.abs(xc) ** 2

    def moment(p, q):
        return np.mean(xc ** (p - q) * xs**q, axis=1)

    M20, M21, M22 = moment(2, 0), moment(2, 1), moment(2, 2)
    M40, M41, M42, M43 = moment(4, 0), moment(4, 1), moment(4, 2), moment(4, 3)
    M60, M61, M62 = moment(6, 0), moment(6, 1), moment(6, 2)
    M63 = np.mean(mag2**3, axis=1)

    C = {
        "C20": M20,
        "C40": M40 - 3 * M20**2,
        "C41": M41 - 3 * M20 * M21,
        "C42": M42 - np.abs(M20) ** 2 - 2 * M21**2,
        "C60": M60 - 15 * M20 * M40 + 30 * M20**3,
        "C61": M61 - 5 * M21 * M40 - 10 * M20 * M41 + 30 * M20**2 * M21,
        "C62": M62 - 6 * M20 * M42 - 8 * M21 * M41 - M22 * M40 + 6 * M20**2 * M22 + 24 * M21**2 * M20,
        "C63": M63 - 9 * M21 * M42 + 12 * M21**3 - 3 * M20 * M43 - 3 * M22 * M41 + 18 * M20 * M21 * M22,
    }
    c21 = np.real(M21) + EPS
    return {name: np.abs(value / c21 ** (int(name[1]) / 2)) ** (2 / int(name[1])) for name, value in C.items()}


def extract_features(iq: np.ndarray) -> np.ndarray:
    """(N, 2, L) I/Q -> (N, len(FEATURE_NAMES)) float32 feature matrix."""
    x = unit_power(to_complex(iq))
    xc = unit_power(x - x.mean(axis=1, keepdims=True))

    feats = {}
    feats.update(amplitude_features(x))
    feats.update(phase_features(x))
    feats.update(frequency_features(x))
    feats.update(spectral_features(xc))
    feats.update(cumulant_features(xc))
    return np.stack([feats[name] for name in FEATURE_NAMES], axis=1).astype(np.float32)
