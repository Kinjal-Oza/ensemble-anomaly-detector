"""
Training pipeline — fetches data from Prometheus, extracts features, trains ensemble.
Entry point: python -m ensemble_anomaly_detector.train
"""

from __future__ import annotations

import argparse
import logging
import os
import time

import numpy as np

from .ensemble import EnsembleDetector, TrainingConfig
from .features import FeatureExtractor

logger = logging.getLogger(__name__)


def train(
    prometheus_url: str,
    service: str,
    window_hours: int = 24,
    output_dir: str = "models/",
    window_size: int = 60,
    config: TrainingConfig = None,
    prometheus_token: str = None,
) -> EnsembleDetector:
    """
    End-to-end training pipeline.
    1. Fetch window_hours of Prometheus metrics
    2. Extract sliding windows
    3. Train LSTM + Isolation Forest
    4. Save to output_dir
    """
    logger.info("Starting training: service=%s window_hours=%d", service, window_hours)

    extractor = FeatureExtractor(window_size=window_size)
    metric_series = extractor.fetch_from_prometheus(
        prometheus_url=prometheus_url,
        service=service,
        window_minutes=window_hours * 60,
        token=prometheus_token,
    )

    logger.info("Fetched %d metrics, extracting windows...", len(metric_series))
    X = extractor.extract_windows(metric_series, normalize=True)
    logger.info("Windows extracted: shape=%s", X.shape)

    if len(X) < 100:
        logger.warning(
            "Only %d training windows — recommend at least 100 for reliable detection. "
            "Consider increasing window_hours.",
            len(X),
        )

    config = config or TrainingConfig(window_size=window_size)
    detector = EnsembleDetector(config)
    detector.fit(X)
    detector.save(output_dir)

    logger.info("Training complete. Models saved to %s", output_dir)
    return detector


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train ensemble anomaly detector")
    parser.add_argument("--prometheus-url", required=True)
    parser.add_argument("--service", required=True)
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--output", default="models/")
    parser.add_argument("--lstm-epochs", type=int, default=50)
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--token", default=None)
    args = parser.parse_args()

    config = TrainingConfig(
        window_size=args.window_size,
        lstm_epochs=args.lstm_epochs,
        iforest_contamination=args.contamination,
    )

    train(
        prometheus_url=args.prometheus_url,
        service=args.service,
        window_hours=args.window_hours,
        output_dir=args.output,
        window_size=args.window_size,
        config=config,
        prometheus_token=args.token,
    )


if __name__ == "__main__":
    main()
