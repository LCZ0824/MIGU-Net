"""Run MIGU-Net inference on a local `.pt` or `.npy` waveform file."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from migu_net.model import InceptionMambaUNet
from migu_net.paths import PUBLIC_WEIGHT_PT, resolve_path


def build_parser():
    parser = argparse.ArgumentParser(description="Run MIGU-Net inference on a local waveform file.")
    parser.add_argument("--input-path", required=True, help="Path to a `.pt` or `.npy` waveform file.")
    parser.add_argument(
        "--output-path",
        default="results/inference_output.npy",
        help="Path for the denoised waveform output.",
    )
    parser.add_argument(
        "--weights",
        default=str(PUBLIC_WEIGHT_PT.relative_to(ROOT)),
        help="Path to the public MIGU-Net checkpoint.",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device string.")
    return parser


def _load_input(path: Path) -> torch.Tensor:
    if path.suffix == ".npy":
        array = np.load(path)
        tensor = torch.from_numpy(array).float()
    elif path.suffix == ".pt":
        tensor = torch.load(path, map_location="cpu").float()
    else:
        raise ValueError("Only `.npy` and `.pt` inputs are supported.")

    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 2:
        if tensor.shape[0] == 1:
            tensor = tensor.unsqueeze(0)
        else:
            tensor = tensor.unsqueeze(1)
    elif tensor.ndim != 3:
        raise ValueError(f"Unsupported input shape: {tuple(tensor.shape)}")
    return tensor


def run_inference(input_path: str | Path, output_path: str | Path, weights: str | Path, device: str = "cuda:0") -> Path:
    input_path = Path(input_path)
    output_path = Path(output_path)
    weight_path = resolve_path(str(weights), PUBLIC_WEIGHT_PT) if not Path(weights).is_absolute() else Path(weights)
    runtime_device = torch.device(device if torch.cuda.is_available() else "cpu")

    if not input_path.exists():
        raise FileNotFoundError(f"Input waveform not found: {input_path}")
    if not weight_path.exists():
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    model = InceptionMambaUNet(freq_mode="mlp", use_skip_gate=True, bottleneck_mode="bimamba").to(runtime_device)
    state = torch.load(weight_path, map_location=runtime_device)
    model.load_state_dict(state, strict=True)
    model.eval()

    waveform = _load_input(input_path).to(runtime_device)
    with torch.no_grad():
        denoised = model(waveform).detach().cpu().numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, denoised)
    return output_path


def main():
    parser = build_parser()
    args = parser.parse_args()
    output_path = run_inference(
        input_path=args.input_path,
        output_path=args.output_path,
        weights=args.weights,
        device=args.device,
    )
    print(f"Saved denoised waveform to: {output_path}")


if __name__ == "__main__":
    main()
