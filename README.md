# MIGU-Net

MIGU-Net is a single-pass ECG denoising model designed to improve signal restoration while preserving diagnostic morphology.

This public release packages the core model, the public-benchmark training and evaluation scripts, and the released public checkpoint used for the paper-aligned benchmark verification.

## What Is Included

- The public MIGU-Net model implementation
- Training and evaluation scripts for the public benchmark
- A released public checkpoint: `weights/migu_net_public_weights.pt`
- Minimal tests for import, release hygiene, and metric-alignment checks

## What Is Not Included

- Private clinical data
- External clinical benchmark assets
- Downstream diagnostic assets
- Full paper and submission materials
- Baseline model bundles

## Installation

Python and CUDA package compatibility depends on your environment. Install PyTorch first for your platform, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The released model relies on `mamba-ssm`. The local verification in this project was run in a CUDA-enabled environment.

## Released Checkpoint

The public checkpoint is stored at:

```text
weights/migu_net_public_weights.pt
```

Reviewed release hash:

```text
c60ad25b938bebc0cc50804bb96178649c3b9eba96f442d8ec4aa371830fd432
```

## Public Benchmark Evaluation

If you want to train MIGU-Net on the public benchmark from scratch:

```bash
python scripts/train_public.py \
  --data-path /path/to/ECG_Dataset.pt \
  --weights results/checkpoints/train_public_l1_seed1234.pt \
  --log-file results/logs/train_public_l1_seed1234.csv
```

To evaluate the released checkpoint on the public benchmark:

```bash
python scripts/eval_public.py \
  --weights weights/migu_net_public_weights.pt \
  --data-path /path/to/ECG_Dataset.pt \
  --save-path results/metrics/public_per_sample_metrics.npz
```

## Inference Example

To denoise a local waveform file:

```bash
python scripts/infer_example.py \
  --input-path /path/to/noisy_waveform.npy \
  --output-path results/inference_output.npy
```

## Paper-Aligned Public Metrics

For the public test set (`n = 5,012`), the paper reports:

- `ImSNR = 14.38 dB`
- `CosSim = 0.9642`

This repository treats those values as the canonical public release numbers. The release verification step recomputes the public metrics from the released checkpoint and checks that the results remain paper-aligned within the agreed tolerance.

## Reproducibility Boundary

This repository is intended to reproduce the public benchmark workflow only. External clinical and downstream diagnostic results are reported in the paper, but they are not fully reproducible from this public repository because the corresponding private data are not distributed here.

## Citation

If you use this repository, please cite the MIGU-Net paper.
