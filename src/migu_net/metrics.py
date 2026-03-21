"""Metric definitions used for the public MIGU-Net evaluation."""

import numpy as np


def _to_3d(x: np.ndarray) -> np.ndarray:
    if x.ndim == 2:
        return x[:, :, None]
    return x


def _snr(y_clean: np.ndarray, y_est: np.ndarray) -> np.ndarray:
    numerator = np.sum(np.square(y_clean), axis=1)
    denominator = np.sum(np.square(y_est - y_clean), axis=1)
    return 10 * np.log10((numerator + 1e-8) / (denominator + 1e-8))


def metrics_tfcdiff(clean: np.ndarray, pred: np.ndarray, noisy: np.ndarray):
    """Compute the standard ECG denoising metrics used in the paper.

    Inputs may use shape `(batch, length)` or `(batch, length, 1)`.
    """

    clean = _to_3d(clean)
    pred = _to_3d(pred)
    noisy = _to_3d(noisy)

    ssd = np.sum(np.square(clean - pred), axis=1)
    mad = np.max(np.abs(clean - pred), axis=1)

    clean_mean = np.mean(clean, axis=1, keepdims=True)
    numerator = np.sum(np.square(pred - clean), axis=1)
    denominator = np.sum(np.square(clean - clean_mean), axis=1) + 1e-8
    prd = np.sqrt(numerator / denominator) * 100

    cossim = []
    clean_2d = np.squeeze(clean, axis=-1)
    pred_2d = np.squeeze(pred, axis=-1)
    for idx in range(len(clean_2d)):
        clean_sample = clean_2d[idx]
        pred_sample = pred_2d[idx]
        denom = (np.linalg.norm(clean_sample) * np.linalg.norm(pred_sample)) + 1e-8
        cossim.append(np.dot(clean_sample, pred_sample) / denom)
    cossim = np.array(cossim)

    snr_in = _snr(clean, noisy)
    snr_out = _snr(clean, pred)
    snr_improve = snr_out - snr_in

    return {
        "SSD": ssd,
        "MAD": mad,
        "PRD": prd,
        "CosSim": cossim,
        "SNR_in": snr_in,
        "SNR_out": snr_out,
        "ImSNR": snr_improve,
    }
