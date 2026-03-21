"""Evaluate the public MIGU-Net checkpoint on the public ECG benchmark."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from migu_net.data import load_ecg_dataset
from migu_net.metrics import metrics_tfcdiff
from migu_net.model import InceptionMambaUNet
from migu_net.paths import (
    DEFAULT_PUBLIC_DATA_PT,
    METRICS_DIR,
    PUBLIC_METRICS_NPZ,
    PUBLIC_WEIGHT_PT,
    ensure_runtime_dirs,
    resolve_path,
)


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate MIGU-Net on the public ECG denoising benchmark.")
    parser.add_argument(
        "--weights",
        default=str(PUBLIC_WEIGHT_PT.relative_to(ROOT)),
        help="Path to the public MIGU-Net weight file.",
    )
    parser.add_argument("--data-path", default=None, help="Path to ECG_Dataset.pt or ECG_Dataset.npz.")
    parser.add_argument("--save-path", default=None, help="Path for the per-sample metrics `.npz` output.")
    parser.add_argument("--device", default="cuda:0", help="Torch device string.")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit the number of test samples for smoke runs.")
    parser.add_argument("--freq-mode", choices=["mlp", "bandsplit", "none"], default="mlp", help="Frequency calibration mode.")
    parser.add_argument(
        "--bottleneck-mode",
        choices=["bimamba", "unimamba", "transformer"],
        default="bimamba",
        help="Long-context bottleneck mode.",
    )
    parser.add_argument("--no-skip-gate", action="store_true", help="Disable SkipGate.")
    return parser


def _to_numpy(x):
    return x.detach().cpu().numpy()


def evaluate(args):
    ensure_runtime_dirs()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_path = resolve_path(args.data_path, DEFAULT_PUBLIC_DATA_PT)
    weight_path = resolve_path(args.weights, PUBLIC_WEIGHT_PT)
    if args.save_path is None:
        save_path = METRICS_DIR / f"smoke_public_{args.max_samples}samples.npz" if args.max_samples is not None else PUBLIC_METRICS_NPZ
    else:
        save_path = resolve_path(args.save_path, PUBLIC_METRICS_NPZ)
        if args.max_samples is not None and save_path.resolve() == PUBLIC_METRICS_NPZ.resolve():
            raise ValueError(
                "Do not overwrite the canonical public metrics file while running a smoke evaluation. "
                "Use the default smoke path or pass a dedicated --save-path."
            )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Public dataset not found: {data_path}. "
            "Pass --data-path explicitly or place ECG_Dataset.pt under the local data/ directory."
        )
    if not weight_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    _, _, x_test, y_test = load_ecg_dataset(data_path)
    if args.max_samples is not None:
        x_test = x_test[: args.max_samples]
        y_test = y_test[: args.max_samples]
    x_test = torch.from_numpy(x_test).float()
    y_test = torch.from_numpy(y_test).float()
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)

    model = InceptionMambaUNet(
        freq_mode=args.freq_mode,
        use_skip_gate=not args.no_skip_gate,
        bottleneck_mode=args.bottleneck_mode,
    ).to(device)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    all_clean = []
    all_pred = []
    all_noisy = []

    with torch.no_grad():
        for noisy, clean in test_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            pred = model(noisy)
            all_noisy.append(_to_numpy(noisy))
            all_clean.append(_to_numpy(clean))
            all_pred.append(_to_numpy(pred))

    all_noisy = np.transpose(np.concatenate(all_noisy, axis=0), (0, 2, 1))
    all_clean = np.transpose(np.concatenate(all_clean, axis=0), (0, 2, 1))
    all_pred = np.transpose(np.concatenate(all_pred, axis=0), (0, 2, 1))

    metric_payload = metrics_tfcdiff(all_clean, all_pred, all_noisy)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path, **metric_payload)

    print(f"Evaluated samples: {len(x_test)}")
    print(f"Saved per-sample metrics to: {save_path}")
    print(f"Mean ImSNR: {metric_payload['ImSNR'].mean():.4f}")
    print(f"Mean CosSim: {metric_payload['CosSim'].mean():.4f}")


def main():
    parser = build_parser()
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
