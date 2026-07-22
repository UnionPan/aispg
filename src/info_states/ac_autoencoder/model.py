"""MLP autoencoder for Almgren-Chriss low-dimensional observations."""

from __future__ import annotations

import torch
import torch.nn as nn


class ACAutoencoder(nn.Module):
    """MLP autoencoder for low-dimensional A-C observation vectors.

    Unlike the grid autoencoder (CNN-based for spatial observations),
    this operates on the small observation vectors from the multi-agent
    Almgren-Chriss environment (price, inventory, cumulative trades,
    time, etc. -- typically 4-8 dims).

    The autoencoder compresses per-step observations. For temporal
    compression over full histories, pair with an LSTM or Transformer
    downstream (see ae_lstm.py / ae_transformer.py).
    """

    def __init__(self, obs_dim: int, latent_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode observations to latent space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors back to observation space."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full reconstruction: encode then decode."""
        z = self.encode(x)
        return self.decode(z)
