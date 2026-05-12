"""
LSTM Autoencoder for temporal anomaly detection.

Architecture: Encoder (LSTM stack) → bottleneck → Decoder (LSTM stack) → reconstruction.
Anomaly score = mean squared reconstruction error, normalized by training baseline.

Designed for variable-length time series of network metrics.
Pure PyTorch — no external ML framework dependency.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LSTMConfig:
    input_dim: int = 16           # number of features per time step
    hidden_dim: int = 64          # LSTM hidden state size
    num_layers: int = 2           # stacked LSTM depth
    dropout: float = 0.2
    window_size: int = 60         # time steps per sample
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    early_stopping_patience: int = 5
    device: str = "cpu"           # "cpu" | "cuda" | "mps"


class LSTMAutoencoder:
    """
    LSTM Autoencoder trained on normal traffic patterns.
    High reconstruction error → input deviates from learned normal → anomaly.
    """

    def __init__(self, config: LSTMConfig):
        self.config = config
        self._model = None
        self._threshold: float = float("inf")
        self._baseline_mean: float = 0.0
        self._baseline_std: float = 1.0
        self._fitted = False

        try:
            import torch
            self._torch = torch
        except ImportError:
            raise ImportError(
                "PyTorch is required for LSTMAutoencoder. "
                "Install: pip install torch --index-url https://download.pytorch.org/whl/cpu"
            )

    def _build_model(self):
        """Build the encoder-decoder architecture."""
        import torch
        import torch.nn as nn

        class _Encoder(nn.Module):
            def __init__(self, input_dim, hidden_dim, num_layers, dropout):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_dim, hidden_dim, num_layers,
                    batch_first=True, dropout=dropout if num_layers > 1 else 0,
                )

            def forward(self, x):
                _, (h, _) = self.lstm(x)
                return h[-1]  # last layer hidden state = bottleneck

        class _Decoder(nn.Module):
            def __init__(self, hidden_dim, input_dim, window_size, num_layers, dropout):
                super().__init__()
                self.window_size = window_size
                self.lstm = nn.LSTM(
                    hidden_dim, hidden_dim, num_layers,
                    batch_first=True, dropout=dropout if num_layers > 1 else 0,
                )
                self.output_layer = nn.Linear(hidden_dim, input_dim)

            def forward(self, h):
                # Repeat bottleneck across all time steps
                h_repeated = h.unsqueeze(1).repeat(1, self.window_size, 1)
                out, _ = self.lstm(h_repeated)
                return self.output_layer(out)

        class _AutoencoderModel(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.encoder = _Encoder(cfg.input_dim, cfg.hidden_dim, cfg.num_layers, cfg.dropout)
                self.decoder = _Decoder(cfg.hidden_dim, cfg.input_dim, cfg.window_size, cfg.num_layers, cfg.dropout)

            def forward(self, x):
                bottleneck = self.encoder(x)
                reconstruction = self.decoder(bottleneck)
                return reconstruction

        return _AutoencoderModel(self.config).to(self.config.device)

    def fit(self, X: np.ndarray) -> "LSTMAutoencoder":
        """
        Train on normal traffic windows.
        X shape: (n_samples, window_size, n_features)
        """
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        logger.info(
            "Training LSTM Autoencoder: samples=%d window=%d features=%d",
            len(X), self.config.window_size, self.config.input_dim,
        )

        self._model = self._build_model()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.config.learning_rate)
        criterion = nn.MSELoss()

        X_tensor = torch.FloatTensor(X).to(self.config.device)
        dataset = TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=True)

        best_loss = float("inf")
        patience_counter = 0

        for epoch in range(self.config.epochs):
            self._model.train()
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad()
                reconstruction = self._model(batch)
                loss = criterion(reconstruction, batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            if (epoch + 1) % 10 == 0:
                logger.info("Epoch %d/%d loss=%.6f", epoch + 1, self.config.epochs, avg_loss)

            # Early stopping
            if avg_loss < best_loss - 1e-6:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.config.early_stopping_patience:
                    logger.info("Early stopping at epoch %d", epoch + 1)
                    break

        # Compute threshold from reconstruction errors on training data
        train_errors = self._compute_errors(X)
        self._baseline_mean = float(np.mean(train_errors))
        self._baseline_std = float(np.std(train_errors))
        # Threshold = mean + 3σ (covers 99.7% of normal traffic)
        self._threshold = self._baseline_mean + 3.0 * self._baseline_std
        self._fitted = True

        logger.info(
            "Training complete: threshold=%.6f (mean=%.6f std=%.6f)",
            self._threshold, self._baseline_mean, self._baseline_std,
        )
        return self

    def _compute_errors(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample reconstruction errors."""
        import torch
        self._model.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(X), self.config.batch_size):
                batch = torch.FloatTensor(X[i:i + self.config.batch_size]).to(self.config.device)
                reconstruction = self._model(batch)
                mse = ((batch - reconstruction) ** 2).mean(dim=(1, 2))
                errors.extend(mse.cpu().numpy().tolist())
        return np.array(errors)

    def score(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Score windows.
        Returns (raw_errors, normalized_scores) where score > 1.0 = anomaly.
        normalized_score = (error - mean) / std
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        raw_errors = self._compute_errors(X)
        normalized = (raw_errors - self._baseline_mean) / (self._baseline_std + 1e-8)
        return raw_errors, normalized

    def is_anomaly(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (is_anomaly_boolean_array, reconstruction_error_array).
        """
        raw_errors, _ = self.score(X)
        return raw_errors > self._threshold, raw_errors

    def save(self, path: str):
        """Save model weights and threshold to disk."""
        import torch
        state = {
            "model_state": self._model.state_dict(),
            "config": self.config.__dict__,
            "threshold": self._threshold,
            "baseline_mean": self._baseline_mean,
            "baseline_std": self._baseline_std,
        }
        torch.save(state, path)
        logger.info("LSTM Autoencoder saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "LSTMAutoencoder":
        """Load saved model."""
        import torch
        state = torch.load(path, map_location="cpu")
        config = LSTMConfig(**state["config"])
        model = cls(config)
        model._model = model._build_model()
        model._model.load_state_dict(state["model_state"])
        model._threshold = state["threshold"]
        model._baseline_mean = state["baseline_mean"]
        model._baseline_std = state["baseline_std"]
        model._fitted = True
        logger.info("LSTM Autoencoder loaded from %s (threshold=%.6f)", path, model._threshold)
        return model
