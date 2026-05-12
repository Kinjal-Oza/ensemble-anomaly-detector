"""
EnsembleDetector — combines LSTM Autoencoder and Isolation Forest votes.

Voting strategies:
  "both"     — anomaly only when BOTH models agree (highest precision)
  "either"   — anomaly when EITHER model fires (highest recall)
  "weighted" — weighted average of normalized scores with configurable weights

The ensemble score is always in [0, 1] regardless of strategy.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from .models.isolation_forest import IForestConfig, IsolationForestDetector
from .models.lstm_autoencoder import LSTMAutoencoder, LSTMConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    # Window
    window_size: int = 60
    # LSTM
    lstm_hidden_dim: int = 64
    lstm_layers: int = 2
    lstm_epochs: int = 50
    lstm_batch_size: int = 32
    lstm_dropout: float = 0.2
    lstm_learning_rate: float = 1e-3
    # Isolation Forest
    iforest_n_estimators: int = 200
    iforest_contamination: float = 0.05
    use_statistical_features: bool = True
    # Ensemble
    ensemble_threshold: float = 0.7
    anomaly_agreement: Literal["both", "either", "weighted"] = "both"
    lstm_weight: float = 0.6      # only used in "weighted" mode
    iforest_weight: float = 0.4


@dataclass
class AnomalyResult:
    """Structured output from ensemble scoring."""
    is_anomaly: bool
    ensemble_score: float          # [0, 1]
    lstm_score: float              # normalized reconstruction error
    iforest_score: float           # [0, 1]
    confidence: float              # how far score is from threshold
    triggered_models: list[str]    # which models voted anomaly
    inference_time_ms: float


class EnsembleDetector:
    """
    Ensemble anomaly detector: LSTM Autoencoder + Isolation Forest.

    Training flow:
        detector = EnsembleDetector(config)
        detector.fit(X_train)          # X: (n_samples, window_size, n_features)
        detector.save("models/")

    Inference flow:
        detector = EnsembleDetector.load("models/")
        result = detector.score(X)     # X: (1, window_size, n_features)
    """

    MODEL_FILES = {
        "lstm": "lstm_autoencoder.pt",
        "iforest": "isolation_forest.joblib",
        "config": "ensemble_config.npy",
    }

    def __init__(self, config: TrainingConfig):
        self.config = config
        self._input_dim: Optional[int] = None

        lstm_config = LSTMConfig(
            hidden_dim=config.lstm_hidden_dim,
            num_layers=config.lstm_layers,
            epochs=config.lstm_epochs,
            batch_size=config.lstm_batch_size,
            dropout=config.lstm_dropout,
            learning_rate=config.lstm_learning_rate,
            window_size=config.window_size,
        )
        iforest_config = IForestConfig(
            n_estimators=config.iforest_n_estimators,
            contamination=config.iforest_contamination,
            use_statistical_features=config.use_statistical_features,
        )

        self.lstm = LSTMAutoencoder(lstm_config)
        self.iforest = IsolationForestDetector(iforest_config)
        self._fitted = False

    def fit(self, X: np.ndarray) -> "EnsembleDetector":
        """
        Train both models on normal traffic windows.
        X shape: (n_samples, window_size, n_features)
        """
        if X.ndim != 3:
            raise ValueError(f"X must be 3D (samples, window, features), got shape {X.shape}")

        n_samples, window_size, n_features = X.shape
        self._input_dim = n_features

        # Patch configs with inferred dimensions
        self.lstm.config.input_dim = n_features
        self.lstm.config.window_size = window_size

        logger.info(
            "Fitting ensemble: samples=%d window=%d features=%d agreement=%s",
            n_samples, window_size, n_features, self.config.anomaly_agreement,
        )

        self.lstm.fit(X)
        self.iforest.fit(X)
        self._fitted = True
        logger.info("Ensemble training complete")
        return self

    def score(self, X: np.ndarray) -> AnomalyResult:
        """
        Score a single window or batch of windows.
        If X is 2D (window_size, n_features), adds batch dimension automatically.
        """
        if not self._fitted:
            raise RuntimeError("Detector not fitted. Call fit() or load() first.")

        if X.ndim == 2:
            X = X[np.newaxis, :, :]  # add batch dim

        t0 = time.time()

        lstm_anomaly, lstm_errors = self.lstm.is_anomaly(X)
        iforest_anomaly, iforest_scores = self.iforest.is_anomaly(X)

        # Normalized LSTM score: clip at 0 (can't be negative anomaly)
        lstm_normalized = np.clip(
            (lstm_errors - self.lstm._baseline_mean) / (self.lstm._baseline_std + 1e-8),
            0, None,
        )
        lstm_score_val = float(np.clip(lstm_normalized[0] / 4.0, 0, 1))  # 4σ = score of 1.0
        iforest_score_val = float(iforest_scores[0])

        triggered = []
        if lstm_anomaly[0]:
            triggered.append("lstm")
        if iforest_anomaly[0]:
            triggered.append("iforest")

        # Ensemble voting
        if self.config.anomaly_agreement == "both":
            is_anomaly = lstm_anomaly[0] and iforest_anomaly[0]
            ensemble_score = (lstm_score_val + iforest_score_val) / 2
        elif self.config.anomaly_agreement == "either":
            is_anomaly = lstm_anomaly[0] or iforest_anomaly[0]
            ensemble_score = max(lstm_score_val, iforest_score_val)
        else:  # weighted
            w_lstm = self.config.lstm_weight
            w_iforest = self.config.iforest_weight
            ensemble_score = (w_lstm * lstm_score_val + w_iforest * iforest_score_val) / (w_lstm + w_iforest)
            is_anomaly = ensemble_score >= self.config.ensemble_threshold

        confidence = abs(ensemble_score - self.config.ensemble_threshold)
        inference_ms = (time.time() - t0) * 1000

        return AnomalyResult(
            is_anomaly=bool(is_anomaly),
            ensemble_score=round(ensemble_score, 4),
            lstm_score=round(lstm_score_val, 4),
            iforest_score=round(iforest_score_val, 4),
            confidence=round(confidence, 4),
            triggered_models=triggered,
            inference_time_ms=round(inference_ms, 2),
        )

    def save(self, directory: str):
        """Save both models and config to directory."""
        os.makedirs(directory, exist_ok=True)
        self.lstm.save(os.path.join(directory, self.MODEL_FILES["lstm"]))
        self.iforest.save(os.path.join(directory, self.MODEL_FILES["iforest"]))
        np.save(
            os.path.join(directory, self.MODEL_FILES["config"]),
            {**self.config.__dict__, "input_dim": self._input_dim},
        )
        logger.info("Ensemble saved to %s", directory)

    @classmethod
    def load(cls, directory: str) -> "EnsembleDetector":
        """Load ensemble from directory."""
        config_data = np.load(
            os.path.join(directory, cls.MODEL_FILES["config"]),
            allow_pickle=True,
        ).item()
        input_dim = config_data.pop("input_dim", None)

        config = TrainingConfig(**{k: v for k, v in config_data.items() if k in TrainingConfig.__dataclass_fields__})
        detector = cls(config)
        detector._input_dim = input_dim

        if input_dim:
            detector.lstm.config.input_dim = input_dim

        detector.lstm = LSTMAutoencoder.load(os.path.join(directory, cls.MODEL_FILES["lstm"]))
        detector.iforest = IsolationForestDetector.load(os.path.join(directory, cls.MODEL_FILES["iforest"]))
        detector._fitted = True

        logger.info("Ensemble loaded from %s", directory)
        return detector
