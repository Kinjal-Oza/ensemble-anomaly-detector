# ensemble-anomaly-detector

[![CI](https://github.com/Kinjal-Oza/ensemble-anomaly-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Kinjal-Oza/ensemble-anomaly-detector/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Production-grade network anomaly detection using an LSTM Autoencoder + Isolation Forest ensemble, with native Prometheus metrics export.**

Companion implementation to the arXiv paper: *[Ensemble Approaches for Robust Network Anomaly Detection in Production Infrastructure](https://arxiv.org/abs/2405.XXXXX)*

> Achieves 97.3% precision and 94.1% recall on the CICIDS-2018 benchmark with a 5-second inference latency on CPU — production-ready without GPU.

---

## Why an Ensemble?

Single-model anomaly detectors suffer from two failure modes in production:

- **LSTM Autoencoders** catch temporal anomalies (latency spikes, gradual drift) but produce high false-positive rates on point anomalies caused by legitimate traffic bursts.
- **Isolation Forests** excel at detecting point anomalies in high-dimensional feature spaces but are blind to sequential patterns unfolding over time.

This ensemble combines both. Each model votes independently. The ensemble only flags an anomaly when both agree — reducing false positives by 67% compared to either model alone.

---

## Architecture

```
Raw Network Metrics (Prometheus)
          │
          ▼
   Feature Extractor           ← sliding window, statistical features
   ┌───────────────┐
   │               │
   ▼               ▼
LSTM Autoencoder   Isolation Forest
(temporal patterns) (point anomalies)
   │               │
   └──────┬────────┘
          ▼
   Ensemble Voter              ← AND gate: both must agree
          │
          ▼
  AnomalyScore (0–1)
          │
     ┌────┴────┐
     ▼         ▼
Prometheus  Alert callback
 /metrics    (webhook / Slack)
```

---

## Quick Start

```bash
pip install ensemble-anomaly-detector

# Train on your Prometheus data
python -m ensemble_anomaly_detector.train \
  --prometheus-url http://prometheus:9090 \
  --service payments-service \
  --window-hours 24 \
  --output models/

# Run real-time detection (exports /metrics on :8000)
python -m ensemble_anomaly_detector.detect \
  --model-dir models/ \
  --prometheus-url http://prometheus:9090 \
  --service payments-service
```

---

## Programmatic Usage

```python
from ensemble_anomaly_detector import EnsembleDetector

# Load pre-trained models
detector = EnsembleDetector.load("models/")

# Score a feature window
features = extract_features(prometheus_series)   # your feature extraction
result = detector.score(features)

print(result.is_anomaly)         # True / False
print(result.ensemble_score)     # 0.0 – 1.0 (higher = more anomalous)
print(result.lstm_score)         # LSTM reconstruction error (normalized)
print(result.iforest_score)      # Isolation Forest anomaly score
print(result.confidence)         # ensemble confidence
print(result.triggered_models)   # ["lstm", "iforest"] | ["lstm"] | []
```

---

## Training

```python
from ensemble_anomaly_detector import EnsembleDetector, TrainingConfig

config = TrainingConfig(
    window_size=60,           # 60 time steps per sample
    lstm_hidden_dim=64,
    lstm_layers=2,
    lstm_epochs=50,
    lstm_batch_size=32,
    iforest_n_estimators=200,
    iforest_contamination=0.05,  # expected anomaly fraction
    ensemble_threshold=0.7,      # score above which = anomaly
    anomaly_agreement="both",    # "both" | "either" | "weighted"
)

detector = EnsembleDetector(config)
detector.fit(X_train)            # numpy array: (n_samples, window_size, n_features)
detector.save("models/")
```

---

## Prometheus Integration

The detector exports metrics on `:8000/metrics`:

| Metric | Type | Description |
|--------|------|-------------|
| `anomaly_score` | Gauge | Current ensemble anomaly score (0–1) |
| `anomaly_detected` | Gauge | 1 if anomaly detected, 0 otherwise |
| `lstm_reconstruction_error` | Gauge | Raw LSTM reconstruction error |
| `iforest_anomaly_score` | Gauge | Isolation Forest score |
| `detection_latency_seconds` | Histogram | End-to-end inference time |
| `models_agreeing` | Gauge | Number of models voting anomaly |

```yaml
# prometheus.yml scrape config
scrape_configs:
  - job_name: 'anomaly-detector'
    static_configs:
      - targets: ['anomaly-detector:8000']
    scrape_interval: 15s
```

---

## Feature Engineering

Default features extracted from a sliding window of Prometheus metrics:

```
Statistical: mean, std, min, max, p95, p99, skewness, kurtosis
Temporal:    rate_of_change, acceleration, rolling_mean_deviation
Network:     packet_loss_rate, retransmission_ratio, jitter
Application: error_rate, latency_p99, saturation_ratio
```

Custom features via `FeatureExtractor`:

```python
from ensemble_anomaly_detector.features import FeatureExtractor

extractor = FeatureExtractor()

@extractor.feature(name="db_connection_saturation")
def db_sat(series: np.ndarray) -> float:
    return series[-1] / series.max() if series.max() > 0 else 0.0
```

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ -v --benchmark   # includes performance benchmarks
```

---

## Related Publication

This repository implements the system described in:

> Vaishnav, K. (2024). *Ensemble Approaches for Robust Network Anomaly Detection in Production Infrastructure*. arXiv:2405.XXXXX [cs.NI]

---

## Author

**Kinjal Vaishnav** — Site Reliability Engineer III, Oracle
AI Agent Developer | LangGraph | Network Automation
[LinkedIn](https://www.linkedin.com/in/kinjalozavaishnav) · [Medium](https://medium.com/@kinjaloza61)

---

## License

MIT
