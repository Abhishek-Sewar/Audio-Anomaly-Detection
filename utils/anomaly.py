"""
Anomaly scoring utilities.

Converts raw model outputs (original vs reconstructed spectrogram)
into interpretable anomaly scores and per-band breakdowns.
"""

import numpy as np
from typing import Dict


# Mel band ranges mapped to approximate frequency bands
# (for n_mels=128, sr=16000, fmin=20, fmax=8000)
BAND_RANGES = {
    "sub-bass (20–60 Hz)":    (0,   8),
    "bass (60–250 Hz)":       (8,   28),
    "low-mid (250–500 Hz)":   (28,  44),
    "mid (500–2kHz)":         (44,  80),
    "high-mid (2–4kHz)":      (80,  104),
    "presence (4–6kHz)":      (104, 116),
    "brilliance (6–8kHz)":    (116, 128),
}


def compute_anomaly_score(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """
    Mean squared error between original and reconstructed spectrogram.
    Both inputs: (n_mels, T) float32 in [0, 1].
    Higher score = more anomalous.
    """
    return float(np.mean((original - reconstructed) ** 2))


def compute_mae_score(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Mean absolute error — less sensitive to outlier frames."""
    return float(np.mean(np.abs(original - reconstructed)))


def get_frequency_band_errors(original: np.ndarray,
                               reconstructed: np.ndarray) -> Dict[str, float]:
    """
    Compute mean squared reconstruction error for each named frequency band.
    Useful for telling the LLM *where* in the spectrum the anomaly lives.

    Returns:
        dict mapping band name → MSE score (float)
    """
    errors = {}
    n_mels = original.shape[0]
    for band_name, (lo, hi) in BAND_RANGES.items():
        hi = min(hi, n_mels)
        if lo >= n_mels:
            continue
        orig_slice = original[lo:hi, :]
        recon_slice = reconstructed[lo:hi, :]
        errors[band_name] = float(np.mean((orig_slice - recon_slice) ** 2))
    return errors


def get_anomalous_frames(original: np.ndarray, reconstructed: np.ndarray,
                          percentile: float = 90.0) -> np.ndarray:
    """
    Return a boolean mask of time frames with anomalously high error.
    Useful for highlighting specific moments in the recording.

    Returns:
        (T,) boolean array — True where the frame error exceeds percentile threshold
    """
    frame_errors = np.mean((original - reconstructed) ** 2, axis=0)
    threshold = np.percentile(frame_errors, percentile)
    return frame_errors > threshold


def score_to_severity(score: float, threshold: float) -> str:
    """Map a continuous score to a human-readable severity level."""
    if score < threshold * 0.7:
        return "nominal"
    elif score < threshold:
        return "marginal"
    elif score < threshold * 1.5:
        return "warning"
    else:
        return "critical"


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Area Under the ROC Curve.
    scores: higher = more anomalous
    labels: 0 = normal, 1 = anomaly
    """
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(labels, scores))
