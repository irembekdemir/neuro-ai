"""Relative band power features."""
import numpy as np
from scipy.signal import welch

from .config import SFREQ

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12),
         "sigma": (12, 16), "beta": (16, 30)}


def band_powers(X):
    """X: (n_epochs, n_samples) -> (n_epochs, 6)."""
    freqs, psd = welch(X, fs=SFREQ, nperseg=4 * SFREQ, axis=-1)
    total = psd[:, (freqs >= 0.5) & (freqs < 30)].sum(axis=1) + 1e-12
    feats = [psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) / total
             for lo, hi in BANDS.values()]
    feats.append(np.log(total))  # overall signal strength
    return np.column_stack(feats)
