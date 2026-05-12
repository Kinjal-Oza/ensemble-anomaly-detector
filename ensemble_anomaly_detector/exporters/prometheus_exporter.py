"""
Prometheus metrics exporter for the anomaly detector.
Exposes /metrics on a configurable port using prometheus_client.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

logger = logging.getLogger(__name__)


class AnomalyMetricsExporter:
    """
    Exposes anomaly detection results as Prometheus metrics.
    Runs in a background thread. Thread-safe.

    Metrics exported:
        anomaly_score{service}               — ensemble score [0, 1]
        anomaly_detected{service}            — 1 if anomaly, 0 otherwise
        lstm_reconstruction_error{service}   — raw LSTM score
        iforest_anomaly_score{service}       — Isolation Forest score
        detection_latency_seconds{service}   — histogram of inference times
        models_agreeing{service}             — count of models voting anomaly
    """

    def __init__(self, port: int = 8000, service_label: str = "unknown"):
        self.port = port
        self.service_label = service_label
        self._metrics = {}
        self._server_thread: Optional[threading.Thread] = None
        self._init_metrics()

    def _init_metrics(self):
        try:
            from prometheus_client import Gauge, Histogram, start_http_server
            self._start_http_server = start_http_server

            labels = ["service"]
            self._metrics = {
                "anomaly_score": Gauge(
                    "anomaly_score",
                    "Ensemble anomaly score [0, 1]. Score above threshold = anomaly.",
                    labels,
                ),
                "anomaly_detected": Gauge(
                    "anomaly_detected",
                    "1 if current window is anomalous, 0 otherwise.",
                    labels,
                ),
                "lstm_score": Gauge(
                    "lstm_reconstruction_error",
                    "LSTM Autoencoder normalized reconstruction error.",
                    labels,
                ),
                "iforest_score": Gauge(
                    "iforest_anomaly_score",
                    "Isolation Forest anomaly score [0, 1].",
                    labels,
                ),
                "models_agreeing": Gauge(
                    "models_agreeing",
                    "Number of ensemble models voting anomaly.",
                    labels,
                ),
                "detection_latency": Histogram(
                    "detection_latency_seconds",
                    "End-to-end anomaly detection inference latency.",
                    labels,
                    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
                ),
            }
            logger.info("Prometheus metrics initialized")
        except ImportError:
            logger.warning("prometheus_client not installed — metrics export disabled")
            self._metrics = {}

    def start(self):
        """Start the metrics HTTP server in a background thread."""
        if not self._metrics:
            logger.warning("Metrics server not started — prometheus_client unavailable")
            return

        def _serve():
            self._start_http_server(self.port)
            logger.info("Anomaly detector metrics on http://0.0.0.0:%d/metrics", self.port)
            while True:
                time.sleep(1)

        self._server_thread = threading.Thread(target=_serve, daemon=True)
        self._server_thread.start()

    def update(self, result: "AnomalyResult"):
        """Update all metrics from an AnomalyResult. Thread-safe."""
        if not self._metrics:
            return

        svc = self.service_label
        try:
            self._metrics["anomaly_score"].labels(service=svc).set(result.ensemble_score)
            self._metrics["anomaly_detected"].labels(service=svc).set(1 if result.is_anomaly else 0)
            self._metrics["lstm_score"].labels(service=svc).set(result.lstm_score)
            self._metrics["iforest_score"].labels(service=svc).set(result.iforest_score)
            self._metrics["models_agreeing"].labels(service=svc).set(len(result.triggered_models))
            self._metrics["detection_latency"].labels(service=svc).observe(
                result.inference_time_ms / 1000
            )
        except Exception as e:
            logger.error("Metrics update failed: %s", e)
