"""Small fully-connected autoencoder for tabular numeric matrices."""

from __future__ import annotations

import torch
import torch.nn as nn


class TabularAutoencoder(nn.Module):
    def __init__(self, n_features: int, hidden_dims: list[int] | None = None):
        super().__init__()
        if hidden_dims is None:
            mid = max(8, min(32, n_features // 2))
            bottleneck = max(4, mid // 2)
            hidden_dims = [mid, bottleneck, mid]

        layers_enc: list[nn.Module] = []
        in_dim = n_features
        for h in hidden_dims[:-1]:
            layers_enc.extend([nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(0.05)])
            in_dim = h
        layers_enc.append(nn.Linear(in_dim, hidden_dims[-1]))
        self.encoder = nn.Sequential(*layers_enc)

        layers_dec: list[nn.Module] = []
        in_dim = hidden_dims[-1]
        for h in reversed(hidden_dims[:-1]):
            layers_dec.extend([nn.Linear(in_dim, h), nn.ReLU()])
            in_dim = h
        layers_dec.append(nn.Linear(in_dim, n_features))
        self.decoder = nn.Sequential(*layers_dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
