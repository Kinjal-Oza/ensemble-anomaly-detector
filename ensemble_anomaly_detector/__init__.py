"""
ensemble-anomaly-detector

LSTM Autoencoder + Isolation Forest ensemble for network anomaly detection.
Exports real-time anomaly scores to Prometheus.
"""

from .ensemble import AnomalyResult, EnsembleDetector, TrainingConfig
from .features import FeatureExtractor, FeatureWindow

__version__ = "0.1.0"

__all__ = [
    "EnsembleDetector",
    "TrainingConfig",
    "AnomalyResult",
    "FeatureExtractor",
    "FeatureWindow",
]
