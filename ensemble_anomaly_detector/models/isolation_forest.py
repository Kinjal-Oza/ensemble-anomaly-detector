"""
Isolation Forest wrapper for point anomaly detection.

Scikit-learn's IsolationForest scores each sample by how quickly it can be
isolated from the dataset. Anomalies are isolated in fewer steps.

We flatten the time window into a feature vector and optionally augment
with hand-crafted statistical features before scoring.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class IForestConfig:
    n_estimators: int = 200
    max_samples: str = "auto"      # "auto" = min(256, n_samples)
    contamination: float = 0.05   # expected fraction of anomalies in training data
    max_features: float = 1.0     # fraction of features per tree
    random_state: int = 42
    use_statistical_features: bool = True  # augment raw features with stats
    n_jobs: int = -1               # use all CPU cores


class IsolationForestDetector:
    """
    Isolation Forest anomaly detector.
    Operates on flattened windows + statistical summaries.

    Statistical augmentation improves detection of sustained anomalies that
    look like normal point values but have abnormal variance patterns.
    """

    def __init__(self, config: IForestConfig):
        self.config = config
        self._model = None
        self._threshold: float = 0.0
        self._fitted = False

        try:
            from sklearn.ensemble import IsolationForest as _IForest
            from sklearn.preprocessing import StandardScaler
            self._IForest = _IForest
            self._StandardScaler = StandardScaler
        except ImportError:
            raise ImportError("scikit-learn required: pip install scikit-learn")

    def _augment_features(self, X: np.ndarray) -> np.ndarray:
        """
        Flatten (n_samples, window_size, n_features) → (n_samples, n_flat_features).
        Optionally augment with per-feature statistical summaries.
        """
        n_samples, window_size, n_features = X.shape
        # Flatten raw signal
        X_flat = X.reshape(n_samples, -1)

        if not self.config.use_statistical_features:
            return X_flat

        # Per-feature statistics across the window
        stats = np.concatenate([
            X.mean(axis=1),          # (n_samples, n_features) — mean per feature
            X.std(axis=1),           # standard deviation
            X.max(axis=1),           # max
            X.min(axis=1),           # min
            X[:, -1, :] - X[:, 0, :],  # delta: last - first value
            np.percentile(X, 95, axis=1),  # p95
        ], axis=1)

        return np.concatenate([X_flat, stats], axis=1)

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        """
        Train on normal traffic windows.
        X shape: (n_samples, window_size, n_features)
        """
        logger.info(
            "Training Isolation Forest: samples=%d n_estimators=%d contamination=%.3f",
            len(X), self.config.n_estimators, self.config.contamination,
        )

        X_feat = self._augment_features(X)

        # Standardize features — IForest benefits from similar scales
        self._scaler = self._StandardScaler()
        X_scaled = self._scaler.fit_transform(X_feat)

        self._model = self._IForest(
            n_estimators=self.config.n_estimators,
            max_samples=self.config.max_samples,
            contamination=self.config.contamination,
            max_features=self.config.max_features,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )
        self._model.fit(X_scaled)

        # Compute score threshold from training set
        # sklearn decision_function: negative = more anomalous
        train_scores = self._model.decision_function(X_scaled)
        # Threshold: contamination-th percentile of training scores
        self._threshold = float(np.percentile(train_scores, self.config.contamination * 100))
        self._fitted = True

        logger.info(
            "Isolation Forest trained: feature_dim=%d threshold=%.4f",
            X_scaled.shape[1], self._threshold,
        )
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Return anomaly scores in [0, 1] range.
        Higher = more anomalous.
        sklearn decision_function returns more negative values for anomalies.
        We negate and normalize to [0, 1].
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X_feat = self._augment_features(X)
        X_scaled = self._scaler.transform(X_feat)
        raw_scores = self._model.decision_function(X_scaled)  # negative = anomalous

        # Normalize: invert and scale to [0, 1]
        # More negative raw score → higher anomaly score
        inverted = -raw_scores
        min_s, max_s = inverted.min(), inverted.max()
        if max_s - min_s < 1e-8:
            return np.zeros(len(X))
        normalized = (inverted - min_s) / (max_s - min_s)
        return normalized

    def is_anomaly(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (is_anomaly_boolean_array, anomaly_score_array).
        Uses sklearn's predict method which applies contamination threshold internally.
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X_feat = self._augment_features(X)
        X_scaled = self._scaler.transform(X_feat)
        predictions = self._model.predict(X_scaled)  # 1=normal, -1=anomaly
        scores = self.score(X)
        return predictions == -1, scores

    def save(self, path: str):
        """Persist model to disk using joblib."""
        import joblib
        state = {
            "model": self._model,
            "scaler": self._scaler,
            "config": self.config.__dict__,
            "threshold": self._threshold,
        }
        joblib.dump(state, path)
        logger.info("Isolation Forest saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "IsolationForestDetector":
        """Load saved model."""
        import joblib
        state = joblib.load(path)
        config = IForestConfig(**state["config"])
        detector = cls(config)
        detector._model = state["model"]
        detector._scaler = state["scaler"]
        detector._threshold = state["threshold"]
        detector._fitted = True
        logger.info("Isolation Forest loaded from %s", path)
        return detector
