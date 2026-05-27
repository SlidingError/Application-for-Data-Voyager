"""Train autoencoder on CPU and score per-row reconstruction error."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model.autoencoder import TabularAutoencoder


@dataclass
class AnomalyResult:
    reconstruction_errors: np.ndarray
    threshold: float
    anomalous_mask: np.ndarray
    anomalous_row_pct: float
    epochs_trained: int
    train_loss_final: float
    skipped: bool
    skip_reason: str | None = None


def _get_device(force_cpu: bool = True) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def detect_anomalies(
    X: np.ndarray,
    *,
    epochs: int = 40,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    anomaly_quantile: float = 0.95,
    force_cpu: bool = True,
    random_seed: int = 42,
) -> AnomalyResult:
    """
    Fit autoencoder on all rows; flag rows above quantile of per-row MSE reconstruction error.
    """
    n_samples, n_features = X.shape
    if n_samples < 10 or n_features < 2:
        return AnomalyResult(
            reconstruction_errors=np.zeros(n_samples),
            threshold=0.0,
            anomalous_mask=np.zeros(n_samples, dtype=bool),
            anomalous_row_pct=0.0,
            epochs_trained=0,
            train_loss_final=0.0,
            skipped=True,
            skip_reason="Too few rows or features for autoencoder.",
        )

    torch.manual_seed(random_seed)
    device = _get_device(force_cpu)

    tensor_x = torch.from_numpy(X).to(device)
    dataset = TensorDataset(tensor_x)
    loader = DataLoader(dataset, batch_size=min(batch_size, n_samples), shuffle=True)

    model = TabularAutoencoder(n_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        epoch_loss = 0.0
        batches = 0
        for (batch,) in loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batches += 1
        final_loss = epoch_loss / max(batches, 1)

    model.eval()
    errors = np.zeros(n_samples, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch = tensor_x[start:end]
            recon = model(batch)
            mse = ((recon - batch) ** 2).mean(dim=1).cpu().numpy()
            errors[start:end] = mse

    threshold = float(np.quantile(errors, anomaly_quantile))
    mask = errors > threshold
    pct = 100.0 * mask.sum() / n_samples

    return AnomalyResult(
        reconstruction_errors=errors,
        threshold=threshold,
        anomalous_mask=mask,
        anomalous_row_pct=float(pct),
        epochs_trained=epochs,
        train_loss_final=float(final_loss),
        skipped=False,
    )
