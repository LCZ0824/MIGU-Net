"""Core MIGU-Net model definition for the public release."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_MAMBA_IMPORT_ERROR = None
try:
    from mamba_ssm import Mamba
except ImportError as exc:  # pragma: no cover - runtime dependency path
    Mamba = None
    _MAMBA_IMPORT_ERROR = exc


class _MissingMambaLayer(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        raise ImportError(
            "mamba_ssm is required to instantiate MIGU-Net. "
            "Install the release dependencies in the recommended environment."
        ) from _MAMBA_IMPORT_ERROR


def _mamba_layer():
    return Mamba if Mamba is not None else _MissingMambaLayer


class InceptionDWConv1d(nn.Module):
    """Multi-branch depthwise convolution block for local morphology modeling."""

    def __init__(self, in_channels, out_channels, kernel_sizes=[3, 5, 11], branch_ratio=0.25):
        super().__init__()
        self.gc = int(in_channels * branch_ratio)
        self.split_indexes = (in_channels - 3 * self.gc, self.gc, self.gc, self.gc)

        self.dwconv_s = nn.Conv1d(
            self.gc,
            self.gc,
            kernel_size=kernel_sizes[0],
            padding=kernel_sizes[0] // 2,
            groups=self.gc,
        )
        self.dwconv_m = nn.Conv1d(
            self.gc,
            self.gc,
            kernel_size=kernel_sizes[1],
            padding=kernel_sizes[1] // 2,
            groups=self.gc,
        )
        self.dwconv_l = nn.Conv1d(
            self.gc,
            self.gc,
            kernel_size=kernel_sizes[2],
            padding=kernel_sizes[2] // 2,
            groups=self.gc,
        )

        self.pwconv = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x_id, x_s, x_m, x_l = torch.split(x, self.split_indexes, dim=1)
        out = torch.cat((x_id, self.dwconv_s(x_s), self.dwconv_m(x_m), self.dwconv_l(x_l)), dim=1)
        return self.act(self.bn(self.pwconv(out)))


class BiMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        mamba_cls = _mamba_layer()
        self.forward_mamba = mamba_cls(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.backward_mamba = mamba_cls(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x):
        x_f = self.forward_mamba(x)
        x_b_in = torch.flip(x, [1])
        x_b = self.backward_mamba(x_b_in)
        x_b = torch.flip(x_b, [1])
        out = torch.cat([x_f, x_b], dim=-1)
        out = self.proj(out)
        return self.norm(out + x)


class UniMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        mamba_cls = _mamba_layer()
        self.mamba = mamba_cls(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        out = self.mamba(x)
        return self.norm(out + x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead=8, dim_feedforward=None, dropout=0.0):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward or d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, x):
        return self.block(x)


class FrequencyCalib1d(nn.Module):
    """Lightweight full-band frequency calibration block."""

    def __init__(self, channels):
        super().__init__()
        self.pre = nn.Conv1d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.post = nn.Conv1d(channels, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        spec = torch.fft.rfft(x, dim=-1, norm="ortho")
        mag = torch.abs(spec)
        weight = self.sigmoid(self.post(self.act(self.bn(self.pre(mag)))))
        spec = spec * weight
        return torch.fft.irfft(spec, n=x.shape[-1], dim=-1, norm="ortho")


class BandSplitCalib1d(nn.Module):
    """Band-wise frequency calibration with signal-conditioned gating."""

    def __init__(self, channels, sample_rate=360, bands=None):
        super().__init__()
        self.sample_rate = sample_rate
        self.bands = bands or [
            (0.0, 0.5),
            (0.5, 45.0),
            (45.0, sample_rate / 2),
        ]

        self.full_pre = nn.Conv1d(channels, channels, 1, bias=False)
        self.full_bn = nn.BatchNorm1d(channels)
        self.full_act = nn.GELU()
        self.full_post = nn.Conv1d(channels, channels, 1)
        self.full_gate = nn.Sigmoid()

        self.cond_pool = nn.AdaptiveAvgPool1d(1)
        self.cond_proj = nn.Conv1d(channels, channels * len(self.bands), 1)
        self.cond_gate = nn.Sigmoid()

        self._cached_len = None
        self.register_buffer("_band_masks", torch.empty(0), persistent=False)

    def _build_band_masks(self, n_freq, device):
        freqs = torch.linspace(0, self.sample_rate / 2, n_freq, device=device)
        masks = []
        for idx, (low, high) in enumerate(self.bands):
            if idx == len(self.bands) - 1:
                mask = (freqs >= low) & (freqs <= high)
            else:
                mask = (freqs >= low) & (freqs < high)
            masks.append(mask.float())
        return torch.stack(masks, dim=0)

    def forward(self, x):
        spec = torch.fft.rfft(x, dim=-1, norm="ortho")
        mag = torch.abs(spec)

        full_weight = 0.5 + self.full_gate(self.full_post(self.full_act(self.full_bn(self.full_pre(mag)))))

        batch, channels, _ = x.shape
        cond = self.cond_gate(self.cond_proj(self.cond_pool(x)))
        cond = 0.5 + cond.view(batch, channels, len(self.bands))

        n_freq = mag.shape[-1]
        if self._cached_len != n_freq or self._band_masks.numel() == 0:
            self._band_masks = self._build_band_masks(n_freq, mag.device)
            self._cached_len = n_freq

        band_weight = torch.einsum("bck,kf->bcf", cond, self._band_masks)
        weight = full_weight * band_weight
        spec = spec * weight
        return torch.fft.irfft(spec, n=x.shape[-1], dim=-1, norm="ortho")


class SkipGate(nn.Module):
    """Gate skip features with decoder context to reduce noise leakage."""

    def __init__(self, in_channels, skip_channels):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, skip_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, up, skip):
        gate = self.sigmoid(self.proj(torch.cat([up, skip], dim=1)))
        return skip * gate


class InceptionMambaUNet(nn.Module):
    """MIGU-Net public model definition."""

    def __init__(self, freq_mode="mlp", use_skip_gate=True, bottleneck_mode="bimamba"):
        super().__init__()
        self.use_skip_gate = use_skip_gate
        self.bottleneck_mode = bottleneck_mode

        self.enc1 = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            InceptionDWConv1d(32, 32),
        )
        self.down1 = nn.Conv1d(32, 64, 4, stride=2, padding=1)

        self.enc2 = nn.Sequential(InceptionDWConv1d(64, 64), InceptionDWConv1d(64, 64))
        self.down2 = nn.Conv1d(64, 128, 4, stride=2, padding=1)

        self.enc3 = nn.Sequential(InceptionDWConv1d(128, 128), InceptionDWConv1d(128, 128))
        self.down3 = nn.Conv1d(128, 256, 4, stride=2, padding=1)

        if bottleneck_mode == "bimamba":
            bottleneck_layers = [BiMambaBlock(d_model=256), BiMambaBlock(d_model=256)]
        elif bottleneck_mode == "unimamba":
            bottleneck_layers = [UniMambaBlock(d_model=256), UniMambaBlock(d_model=256)]
        elif bottleneck_mode == "transformer":
            bottleneck_layers = [TransformerBlock(d_model=256), TransformerBlock(d_model=256)]
        else:
            raise ValueError(f"Unsupported bottleneck_mode: {bottleneck_mode}")
        self.bottleneck = nn.Sequential(*bottleneck_layers)

        if freq_mode == "mlp":
            self.freq_calib = FrequencyCalib1d(256)
        elif freq_mode == "bandsplit":
            self.freq_calib = BandSplitCalib1d(256, sample_rate=360)
        elif freq_mode == "none":
            self.freq_calib = None
        else:
            raise ValueError(f"Unsupported freq_mode: {freq_mode}")

        self.up3 = nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1)
        self.dec3 = InceptionDWConv1d(256, 128)
        self.gate3 = SkipGate(256, 128) if use_skip_gate else None

        self.up2 = nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1)
        self.dec2 = InceptionDWConv1d(128, 64)
        self.gate2 = SkipGate(128, 64) if use_skip_gate else None

        self.up1 = nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1)
        self.dec1 = nn.Sequential(
            InceptionDWConv1d(64, 32),
            nn.Conv1d(32, 1, 7, padding=3),
        )
        self.gate1 = SkipGate(64, 32) if use_skip_gate else None

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))

        bottleneck_input = self.down3(e3).permute(0, 2, 1)
        bottleneck_output = self.bottleneck(bottleneck_input).permute(0, 2, 1)
        if self.freq_calib is not None:
            bottleneck_output = bottleneck_output + self.freq_calib(bottleneck_output)

        d3 = self.up3(bottleneck_output)
        if d3.shape[-1] != e3.shape[-1]:
            d3 = F.interpolate(d3, size=e3.shape[-1])
        if self.gate3 is not None:
            e3 = self.gate3(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-1] != e2.shape[-1]:
            d2 = F.interpolate(d2, size=e2.shape[-1])
        if self.gate2 is not None:
            e2 = self.gate2(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-1] != e1.shape[-1]:
            d1 = F.interpolate(d1, size=e1.shape[-1])
        if self.gate1 is not None:
            e1 = self.gate1(d1, e1)
        out = self.dec1(torch.cat([d1, e1], dim=1))

        # Residual learning keeps the prediction anchored to the noisy input.
        return out + x
