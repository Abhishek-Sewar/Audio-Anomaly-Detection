"""
Convolutional Autoencoder for Mel Spectrogram Reconstruction.

Architecture:
  Encoder: 4 conv blocks (Conv2d → BatchNorm → LeakyReLU → MaxPool)
  Bottleneck: fully connected latent space
  Decoder: 4 transposed conv blocks mirroring the encoder

Anomaly detection principle:
  - Train ONLY on normal samples
  - At inference: high reconstruction error → sample is anomalous
  - No anomaly labels needed during training
"""

import torch
import torch.nn as nn
from typing import Tuple


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransposeBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 2,
                 padding: int = 1, output_padding: int = 1, last: bool = False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, kernel, stride=stride,
                               padding=padding, output_padding=output_padding),
        ]
        if last:
            layers.append(nn.Sigmoid())
        else:
            layers += [nn.BatchNorm2d(out_ch), nn.LeakyReLU(0.2, inplace=True)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpectrogramAutoencoder(nn.Module):
    """
    Input: (B, 1, 128, T) — 1-channel mel spectrogram, 128 mel bands
    Output: same shape as input
    Latent dim: 256

    The model is intentionally lightweight so it trains in minutes on CPU.
    For GPU training it will complete in <1 min per epoch on the full DCASE dataset.
    """

    def __init__(self, n_mels: int = 128, latent_dim: int = 256):
        super().__init__()
        self.n_mels = n_mels
        self.latent_dim = latent_dim

        # ── Encoder ──────────────────────────────────────────────────────────
        self.encoder = nn.Sequential(
            ConvBlock(1, 16, kernel=3),
            nn.MaxPool2d(2, 2),          # 128→64

            ConvBlock(16, 32, kernel=3),
            nn.MaxPool2d(2, 2),          # 64→32

            ConvBlock(32, 64, kernel=3),
            nn.MaxPool2d(2, 2),          # 32→16

            ConvBlock(64, 128, kernel=3),
            nn.MaxPool2d(2, 2),          # 16→8
        )

        # Bottleneck (adaptive so variable-length audio works)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.flatten = nn.Flatten()

        self.fc_enc = nn.Sequential(
            nn.Linear(128 * 4 * 4, latent_dim),
            nn.ReLU(inplace=True)
        )
        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.ReLU(inplace=True)
        )

        # ── Decoder ──────────────────────────────────────────────────────────
        self.decoder = nn.Sequential(
            TransposeBlock(128, 64),     # 4→8
            TransposeBlock(64, 32),      # 8→16
            TransposeBlock(32, 16),      # 16→32
            TransposeBlock(16, 1, last=True),  # 32→64 (upsampled further by Upsample)
        )

        # Final resize to match input exactly
        self.upsample = nn.Upsample(size=(n_mels, None), mode="bilinear", align_corners=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = self.pool(h)
        h = self.flatten(h)
        return self.fc_enc(h)

    def decode(self, z: torch.Tensor, target_t: int) -> torch.Tensor:
        h = self.fc_dec(z)
        h = h.view(-1, 128, 4, 4)
        h = self.decoder(h)
        # Resize to (n_mels, target_t)
        h = nn.functional.interpolate(h, size=(self.n_mels, target_t),
                                       mode="bilinear", align_corners=False)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, n_mels, T)"""
        target_t = x.shape[-1]
        z = self.encode(x)
        return self.decode(z, target_t)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Returns per-sample MSE loss."""
        with torch.no_grad():
            recon = self.forward(x)
        return nn.functional.mse_loss(recon, x, reduction="none").mean(dim=(1, 2, 3))


class AnomalyDetector:
    """
    Wraps the autoencoder with a fitted threshold for production use.
    Threshold is set at mean + k*std of reconstruction errors on the validation set.
    """

    def __init__(self, model: SpectrogramAutoencoder, k: float = 3.0):
        self.model = model
        self.k = k
        self.threshold = None
        self.train_mean = None
        self.train_std = None

    def fit_threshold(self, val_errors: list):
        """Call after training with reconstruction errors on normal validation samples."""
        import numpy as np
        errors = np.array(val_errors)
        self.train_mean = errors.mean()
        self.train_std = errors.std()
        self.threshold = self.train_mean + self.k * self.train_std
        return self.threshold

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (anomaly_scores, is_anomalous) for each sample in the batch."""
        scores = self.model.reconstruction_error(x)
        is_anomalous = scores > (self.threshold or 0.025)
        return scores, is_anomalous
