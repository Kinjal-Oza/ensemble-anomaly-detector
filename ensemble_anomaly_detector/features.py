"""
Feature extraction for network metric time series.

Converts raw Prometheus metric arrays into normalized feature windows
suitable for LSTM Autoencoder and Isolation Forest input.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Default Prometheus metric queries for network feature extraction
DEFAULT_METRICS = {
    "request_rate": 'rate(http_requests_total{{service="{service}"}}[1m])',
    "error_rate": 'rate(http_requests_total{{service="{service}",status=~"5.."}}[1m])',
    "latency_p99": 'histogram_quantile(0.99, rate(http_request_duration_seconds_bucket{{service="{service}"}}[1m]))',
    "latency_p50": 'histogram_quantile(0.50, rate(http_request_duration_seconds_bucket{{service="{service}"}}[1m]))',
    "cpu_usage": 'rate(container_cpu_usage_seconds_total{{pod=~"{service}.*"}}[1m])',
    "memory_bytes": 'container_memory_usage_bytes{{pod=~"{service}.*"}}',
    "network_rx": 'rate(container_network_receive_bytes_total{{pod=~"{service}.*"}}[1m])',
    "network_tx": 'rate(container_network_transmit_bytes_total{{pod=~"{service}.*"}}[1m])',
}


@dataclass
class FeatureWindow:
    """A normalized feature window ready for model input."""
    service: str
    start_ts: float
    end_ts: float
    feature_names: list[str]
    data: np.ndarray  # shape: (window_size, n_features)

    @property
    def n_features(self) -> int:
        return self.data.shape[1]

    @property
    def window_size(self) -> int:
        return self.data.shape[0]


class FeatureExtractor:
    """
    Extracts and normalizes feature windows from Prometheus time series.
    Supports custom feature registration via decorator.
    """

    def __init__(self, window_size: int = 60, step_size: int = 10):
        self.window_size = window_size
        self.step_size = step_size
        self._custom_features: dict[str, Callable] = {}
        self._feature_stats: dict[str, dict[str, float]] = {}  # mean/std per feature for normalization

    def feature(self, name: str):
        """
        Decorator to register a custom feature function.

        @extractor.feature(name="db_saturation")
        def db_sat(series: np.ndarray) -> float:
            return series[-1] / series.max() if series.max() > 0 else 0.0
        """
        def decorator(fn: Callable):
            self._custom_features[name] = fn
            logger.info("Registered custom feature: %s", name)

            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                return fn(*args, **kwargs)
            return wrapper
        return decorator

    def extract_windows(
        self,
        metric_series: dict[str, np.ndarray],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Extract sliding windows from metric series.

        metric_series: dict of {metric_name: array of shape (n_timesteps,)}
        Returns: np.ndarray of shape (n_windows, window_size, n_features)
        """
        if not metric_series:
            raise ValueError("metric_series cannot be empty")

        # Align all series to same length
        lengths = [len(v) for v in metric_series.values()]
        n_steps = min(lengths)
        feature_names = list(metric_series.keys())
        n_features = len(feature_names)

        # Stack into (n_steps, n_features)
        raw = np.column_stack([
            metric_series[name][:n_steps]
            for name in feature_names
        ])

        # Replace NaN/inf with 0
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)

        # Add custom features
        if self._custom_features:
            custom_cols = []
            for fname, fn in self._custom_features.items():
                col = np.array([fn(raw[max(0, i - self.window_size):i + 1, :]) for i in range(n_steps)])
                custom_cols.append(col)
                feature_names.append(fname)
            raw = np.column_stack([raw] + custom_cols)

        # Normalize per feature using Z-score
        if normalize:
            raw = self._normalize(raw, fit=(len(self._feature_stats) == 0))

        # Slide windows
        windows = []
        for i in range(0, n_steps - self.window_size + 1, self.step_size):
            windows.append(raw[i:i + self.window_size])

        if not windows:
            raise ValueError(
                f"Not enough data for window_size={self.window_size}. "
                f"Got {n_steps} steps."
            )

        return np.array(windows)  # (n_windows, window_size, n_features)

    def _normalize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Z-score normalize each feature column."""
        if fit:
            self._feature_stats = {
                str(i): {"mean": float(X[:, i].mean()), "std": float(X[:, i].std())}
                for i in range(X.shape[1])
            }

        result = X.copy()
        for i in range(X.shape[1]):
            stats = self._feature_stats.get(str(i), {"mean": 0.0, "std": 1.0})
            std = stats["std"] if stats["std"] > 1e-8 else 1.0
            result[:, i] = (X[:, i] - stats["mean"]) / std
        return result

    def fetch_from_prometheus(
        self,
        prometheus_url: str,
        service: str,
        window_minutes: int = 60,
        token: Optional[str] = None,
    ) -> dict[str, np.ndarray]:
        """
        Convenience method: fetch all default metrics from Prometheus
        and return as a dict of arrays.
        """
        import requests
        session = requests.Session()
        if token:
            session.headers["Authorization"] = f"Bearer {token}"

        import time
        end = time.time()
        start = end - window_minutes * 60

        metric_series = {}
        for metric_name, query_template in DEFAULT_METRICS.items():
            query = query_template.format(service=service)
            try:
                r = session.get(
                    f"{prometheus_url}/api/v1/query_range",
                    params={"query": query, "start": start, "end": end, "step": "60s"},
                    timeout=15,
                )
                r.raise_for_status()
                data = r.json()
                results = data.get("data", {}).get("result", [])
                if results:
                    values = np.array([float(v[1]) for v in results[0].get("values", [])])
                    metric_series[metric_name] = values
                else:
                    logger.debug("No data for metric: %s", metric_name)
                    metric_series[metric_name] = np.zeros(window_minutes)
            except Exception as e:
                logger.warning("Failed to fetch %s: %s", metric_name, e)
                metric_series[metric_name] = np.zeros(window_minutes)

        return metric_series
