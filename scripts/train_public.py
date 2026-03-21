"""Train MIGU-Net on the public ECG denoising benchmark."""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from migu_net.data import load_ecg_dataset
from migu_net.model import InceptionMambaUNet
from migu_net.paths import CHECKPOINTS_DIR, DEFAULT_PUBLIC_DATA_PT, LOGS_DIR, ensure_runtime_dirs, resolve_path


class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=[512, 256, 128, 64]):
        super().__init__()
        self.fft_sizes = fft_sizes

    def forward(self, x, y):
        loss = 0.0
        for n_fft in self.fft_sizes:
            hop_length = n_fft // 4
            window = torch.hann_window(n_fft, device=x.device)
            spec_x = torch.stft(x.squeeze(1), n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
            spec_y = torch.stft(y.squeeze(1), n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
            loss += torch.norm(torch.abs(spec_y) - torch.abs(spec_x), p="fro") / (
                torch.norm(torch.abs(spec_y), p="fro") + 1e-8
            )
            loss += F.l1_loss(torch.log(torch.abs(spec_x) + 1e-8), torch.log(torch.abs(spec_y) + 1e-8))
        return loss / len(self.fft_sizes)


class NegativeCosineSimilarityLoss(nn.Module):
    def __init__(self, center=False):
        super().__init__()
        self.cos = nn.CosineSimilarity(dim=1, eps=1e-8)
        self.center = center

    def forward(self, x, y):
        x = x.squeeze(1)
        y = y.squeeze(1)
        if self.center:
            x = x - x.mean(dim=1, keepdim=True)
            y = y - y.mean(dim=1, keepdim=True)
        return -self.cos(x, y).mean()


class SlopeLoss(nn.Module):
    def forward(self, x, y):
        diff_x = x[:, :, 1:] - x[:, :, :-1]
        diff_y = y[:, :, 1:] - y[:, :, :-1]
        return F.l1_loss(diff_x, diff_y)


class BandWeightedRFFTLoss(nn.Module):
    def __init__(self, sample_rate=360, bands=None):
        super().__init__()
        self.sample_rate = sample_rate
        self.bands = bands or [
            (0.0, 0.5, 1.5),
            (0.5, 45.0, 1.0),
            (45.0, sample_rate / 2, 1.2),
        ]
        self._cached_len = None
        self.register_buffer("_cached_weights", torch.empty(0), persistent=False)

    def _build_weights(self, n_freq, device):
        freqs = torch.linspace(0, self.sample_rate / 2, n_freq, device=device)
        weights = torch.ones_like(freqs)
        for low, high, weight in self.bands:
            mask = (freqs >= low) & (freqs < high)
            weights = torch.where(mask, weights * weight, weights)
        return weights

    def forward(self, x, y):
        spec_x = torch.fft.rfft(x, dim=-1, norm="ortho")
        spec_y = torch.fft.rfft(y, dim=-1, norm="ortho")
        mag_x = torch.abs(spec_x)
        mag_y = torch.abs(spec_y)
        n_freq = mag_x.shape[-1]
        if self._cached_len != n_freq or self._cached_weights.numel() == 0:
            self._cached_weights = self._build_weights(n_freq, mag_x.device)
            self._cached_len = n_freq
        weight = self._cached_weights.view(1, 1, -1)
        return torch.mean(torch.abs(mag_x - mag_y) * weight)


def build_parser():
    parser = argparse.ArgumentParser(description="Train MIGU-Net on the public ECG denoising benchmark.")
    parser.add_argument("--data-path", default=None, help="Path to ECG_Dataset.pt or ECG_Dataset.npz.")
    parser.add_argument(
        "--weights",
        default=str((CHECKPOINTS_DIR / "train_public_l1_seed1234.pt").relative_to(ROOT)),
        help="Output path for the training checkpoint.",
    )
    parser.add_argument(
        "--log-file",
        default=str((LOGS_DIR / "train_public_l1_seed1234.csv").relative_to(ROOT)),
        help="CSV log file written during training.",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device string.")
    parser.add_argument("--val-split", type=float, default=0.3, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for the train/validation split.")
    parser.add_argument("--epochs", type=int, default=400, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=128, help="Training batch size.")
    parser.add_argument("--max-samples", type=int, default=None, help="Limit the number of public samples for smoke runs.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing checkpoint if available.")
    parser.add_argument("--freq-mode", choices=["mlp", "bandsplit", "none"], default="mlp", help="Frequency calibration mode.")
    parser.add_argument(
        "--bottleneck-mode",
        choices=["bimamba", "unimamba", "transformer"],
        default="bimamba",
        help="Long-context bottleneck mode.",
    )
    parser.add_argument("--no-skip-gate", action="store_true", help="Disable SkipGate.")
    parser.add_argument("--w-stft", type=float, default=0.0, help="Weight for the STFT auxiliary loss.")
    parser.add_argument("--w-cossim-center", type=float, default=0.0, help="Weight for centered cosine similarity loss.")
    parser.add_argument("--w-cossim-raw", type=float, default=0.0, help="Weight for raw cosine similarity loss.")
    parser.add_argument("--w-slope", type=float, default=0.0, help="Weight for slope loss.")
    parser.add_argument("--w-rfft", type=float, default=0.0, help="Weight for band-weighted RFFT loss.")
    return parser


def _set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args):
    ensure_runtime_dirs()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_path = resolve_path(args.data_path, DEFAULT_PUBLIC_DATA_PT)
    weight_path = resolve_path(args.weights, CHECKPOINTS_DIR / "train_public_l1_seed1234.pt")
    log_path = resolve_path(args.log_file, LOGS_DIR / "train_public_l1_seed1234.csv")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Public dataset not found: {data_path}. "
            "Pass --data-path explicitly or place ECG_Dataset.pt under the local data/ directory."
        )

    if args.seed is not None:
        _set_seed(args.seed)

    x_dev, y_dev, _, _ = load_ecg_dataset(data_path)
    if args.max_samples is not None:
        x_dev = x_dev[: args.max_samples]
        y_dev = y_dev[: args.max_samples]
    x_dev = torch.from_numpy(x_dev).float()
    y_dev = torch.from_numpy(y_dev).float()

    dataset_dev = TensorDataset(x_dev, y_dev)
    val_size = int(args.val_split * len(dataset_dev))
    train_size = len(dataset_dev) - val_size
    split_generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
    train_dataset, val_dataset = random_split(dataset_dev, [train_size, val_size], generator=split_generator)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = InceptionMambaUNet(
        freq_mode=args.freq_mode,
        use_skip_gate=not args.no_skip_gate,
        bottleneck_mode=args.bottleneck_mode,
    ).to(device)
    if args.resume and weight_path.exists():
        model.load_state_dict(torch.load(weight_path, map_location=device))
        initial_lr = 1e-4
    else:
        initial_lr = 5e-4

    optimizer = optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)

    l1_loss = nn.L1Loss()
    stft_loss_fn = MultiResSTFTLoss()
    cossim_loss_fn = NegativeCosineSimilarityLoss(center=False)
    cossim_center_fn = NegativeCosineSimilarityLoss(center=True)
    slope_loss_fn = SlopeLoss()
    rfft_loss_fn = BandWeightedRFFTLoss(sample_rate=360)

    loss_weights = {
        "stft": args.w_stft,
        "cossim_center": args.w_cossim_center,
        "cossim_raw": args.w_cossim_raw,
        "slope": args.w_slope,
        "rfft": args.w_rfft,
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Time_Sec", "Learning_Rate"])

    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        train_loss_accum = 0.0
        start_time = time.time()

        for noisy, clean in train_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            optimizer.zero_grad()
            pred = model(noisy)

            loss_l1 = l1_loss(pred, clean)
            loss_stft = stft_loss_fn(pred, clean)
            loss_cossim_center = cossim_center_fn(pred, clean)
            loss_cossim_raw = cossim_loss_fn(pred, clean)
            loss_slope = slope_loss_fn(pred, clean)
            loss_rfft = rfft_loss_fn(pred, clean)

            loss = (
                loss_l1
                + loss_weights["stft"] * loss_stft
                + loss_weights["cossim_center"] * loss_cossim_center
                + loss_weights["cossim_raw"] * loss_cossim_raw
                + loss_weights["slope"] * loss_slope
                + loss_weights["rfft"] * loss_rfft
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_accum += loss.item()

        scheduler.step(epoch)

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy = noisy.to(device)
                clean = clean.to(device)
                pred = model(noisy)

                v_l1 = l1_loss(pred, clean)
                v_stft = stft_loss_fn(pred, clean)
                v_cossim_center = cossim_center_fn(pred, clean)
                v_cossim_raw = cossim_loss_fn(pred, clean)
                v_slope = slope_loss_fn(pred, clean)
                v_rfft = rfft_loss_fn(pred, clean)

                val_total += (
                    v_l1
                    + loss_weights["stft"] * v_stft
                    + loss_weights["cossim_center"] * v_cossim_center
                    + loss_weights["cossim_raw"] * v_cossim_raw
                    + loss_weights["slope"] * v_slope
                    + loss_weights["rfft"] * v_rfft
                ).item()

        avg_train_loss = train_loss_accum / len(train_loader)
        avg_val_loss = val_total / len(val_loader)
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            weight_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), weight_path)

        with open(log_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([epoch + 1, avg_train_loss, avg_val_loss, epoch_time, current_lr])

        print(
            f"epoch={epoch + 1} train={avg_train_loss:.6f} "
            f"val={avg_val_loss:.6f} time={epoch_time:.1f}s lr={current_lr:.6e}"
        )


def main():
    parser = build_parser()
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
