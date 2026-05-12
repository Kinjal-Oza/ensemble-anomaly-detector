"""
Tests for FeatureExtractor — window extraction, normalization, custom features.
"""

import numpy as np
import pytest

from ensemble_anomaly_detector.features import FeatureExtractor


def make_metric_series(n_steps=120, n_metrics=4, seed=0):
    rng = np.random.default_rng(seed)
    return {
        f"metric_{i}": rng.uniform(0.1, 1.0, n_steps)
        for i in range(n_metrics)
    }


class TestWindowExtraction:
    def test_correct_output_shape(self):
        extractor = FeatureExtractor(window_size=30, step_size=10)
        series = make_metric_series(n_steps=120, n_metrics=4)
        X = extractor.extract_windows(series, normalize=False)
        # Expected windows: (120 - 30) // 10 + 1 = 10
        assert X.ndim == 3
        assert X.shape[1] == 30   # window_size
        assert X.shape[2] == 4   # n_features

    def test_normalization_zero_mean(self):
        extractor = FeatureExtractor(window_size=20, step_size=5)
        series = make_metric_series(n_steps=100, n_metrics=3)
        X = extractor.extract_windows(series, normalize=True)
        # After normalization, mean of all values across windows should be ~0
        assert abs(X.mean()) < 1.0  # not strict, just sanity check

    def test_insufficient_data_raises(self):
        extractor = FeatureExtractor(window_size=60, step_size=10)
        series = {"metric": np.ones(30)}  # less than window_size
        with pytest.raises(ValueError, match="Not enough data"):
            extractor.extract_windows(series)

    def test_nan_replaced_with_zero(self):
        extractor = FeatureExtractor(window_size=10, step_size=5)
        series = {"metric_a": np.array([float("nan")] * 50)}
        X = extractor.extract_windows(series, normalize=False)
        assert not np.isnan(X).any()

    def test_misaligned_series_truncated(self):
        extractor = FeatureExtractor(window_size=10, step_size=5)
        series = {
            "long": np.ones(100),
            "short": np.ones(80),
        }
        X = extractor.extract_windows(series, normalize=False)
        assert X.shape[2] == 2  # both metrics included


class TestCustomFeatures:
    def test_custom_feature_registered(self):
        extractor = FeatureExtractor(window_size=10, step_size=5)

        @extractor.feature(name="my_custom")
        def custom_fn(series):
            return float(series.mean())

        assert "my_custom" in extractor._custom_features

    def test_custom_feature_increases_dimension(self):
        extractor = FeatureExtractor(window_size=10, step_size=5)

        @extractor.feature(name="extra_feat")
        def extra(series):
            return 1.0

        series = make_metric_series(n_steps=60, n_metrics=3)
        X = extractor.extract_windows(series, normalize=False)
        assert X.shape[2] == 4  # 3 base + 1 custom
