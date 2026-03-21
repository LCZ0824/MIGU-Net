"""Dataset helpers for the public MIGU-Net release."""

from pathlib import Path

import numpy as np

from .paths import DEFAULT_PUBLIC_DATA_NPZ, DEFAULT_PUBLIC_DATA_PT


DEFAULT_DATA_PATHS = [DEFAULT_PUBLIC_DATA_NPZ, DEFAULT_PUBLIC_DATA_PT]


def load_ecg_dataset(path: str | Path | None = None):
    """Return `(x_train, y_train, x_test, y_test)` as NumPy arrays.

    The helper prefers `.npz` files when available. For `.pt` files it lazily imports
    PyTorch and expects the canonical `(x_train, y_train, x_test, y_test)` tuple.
    """

    candidates = [Path(path)] if path else []
    candidates += DEFAULT_DATA_PATHS

    for candidate in candidates:
        candidate = Path(candidate).resolve()
        if not candidate.exists():
            continue
        if candidate.suffix == ".npz":
            data = np.load(candidate)
            return data["X_train"], data["y_train"], data["X_test"], data["y_test"]
        if candidate.suffix == ".pt":
            try:
                import torch
            except Exception as exc:  # pragma: no cover - import error path
                raise RuntimeError("PyTorch is required to load .pt datasets.") from exc
            x_train, y_train, x_test, y_test = torch.load(candidate, map_location="cpu")
            return x_train.numpy(), y_train.numpy(), x_test.numpy(), y_test.numpy()

    raise FileNotFoundError(
        "Could not find ECG_Dataset.npz or ECG_Dataset.pt. "
        "Pass --data-path or place the dataset under the local data/ directory."
    )


def to_batch_length_channel(x: np.ndarray) -> np.ndarray:
    """Convert input arrays to shape `(batch, length, 1)`."""

    if x.ndim == 3 and x.shape[1] == 1:
        return x.transpose(0, 2, 1)
    if x.ndim == 2:
        return x[:, :, None]
    if x.ndim == 3 and x.shape[2] == 1:
        return x
    raise ValueError(f"Unexpected shape: {x.shape}")


def pad_to_length(x: np.ndarray, target_length: int) -> np.ndarray:
    """Right-pad a `(batch, length, 1)` array with the last value."""

    if x.shape[1] == target_length:
        return x
    if x.shape[1] > target_length:
        return x[:, :target_length, :]
    pad_length = target_length - x.shape[1]
    pad = np.repeat(x[:, -1:, :], pad_length, axis=1)
    return np.concatenate([x, pad], axis=1)


def normalize_fcn_dae_dataset(dataset, clip_value: float = 1.0):
    """Normalize a dataset tuple and optionally clip amplitudes."""

    x_train, y_train, x_test, y_test = dataset
    scale = float(np.max(np.abs(y_train)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    normalized = [item / scale for item in (x_train, y_train, x_test, y_test)]
    if clip_value is not None:
        normalized = [np.clip(item, -clip_value, clip_value) for item in normalized]
    return normalized, scale


def ensure_3d(x: np.ndarray) -> np.ndarray:
    """Ensure an array has shape `(batch, length, 1)`."""

    return to_batch_length_channel(x)
