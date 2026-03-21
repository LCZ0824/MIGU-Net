"""Path helpers for the public MIGU-Net release repository."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
WEIGHTS_DIR = ROOT / "weights"
RESULTS_DIR = ROOT / "results"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
METRICS_DIR = RESULTS_DIR / "metrics"
LOGS_DIR = RESULTS_DIR / "logs"

DEFAULT_PUBLIC_DATA_PT = DATA_DIR / "ECG_Dataset.pt"
DEFAULT_PUBLIC_DATA_NPZ = DATA_DIR / "ECG_Dataset.npz"
PUBLIC_WEIGHT_PT = WEIGHTS_DIR / "migu_net_public_weights.pt"
PUBLIC_METRICS_NPZ = METRICS_DIR / "public_per_sample_metrics.npz"


def ensure_runtime_dirs():
    for path in (WEIGHTS_DIR, RESULTS_DIR, CHECKPOINTS_DIR, METRICS_DIR, LOGS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def resolve_path(path_str: str | None, default_path: Path) -> Path:
    if not path_str:
        return default_path
    path = Path(path_str)
    if not path.is_absolute():
        path = ROOT / path
    return path
