"""
Tests for EnsembleDetector — fit, score, save/load, voting strategies.
Uses synthetic data so no infrastructure required.
"""

import os
import tempfile

import numpy as np
import pytest

from ensemble_anomaly_detector import EnsembleDetector, TrainingConfig
from ensemble_anomaly_detector.ensemble import AnomalyResult


def make_normal_windows(n=200, window_size=30, n_features=4, seed=42) -> np.ndarray:
    """Generate synthetic normal traffic windows."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.5, scale=0.1, size=(n, window_size, n_features)).astype(np.float32)


def make_anomalous_window(window_size=30, n_features=4) -> np.ndarray:
    """Generate a single synthetic anomalous window (high amplitude spike)."""
    window = np.ones((1, window_size, n_features), dtype=np.float32) * 0.5
    # Inject spike in the last 5 steps
    window[0, -5:, :] = 5.0
    return window


@pytest.fixture(scope="module")
def trained_detector():
    """Fit a detector once, share across tests."""
    config = TrainingConfig(
        window_size=30,
        lstm_hidden_dim=16,
        lstm_layers=1,
        lstm_epochs=3,
        lstm_batch_size=16,
        iforest_n_estimators=50,
        iforest_contamination=0.05,
        anomaly_agreement="both",
    )
    detector = EnsembleDetector(config)
    X_train = make_normal_windows(n=150, window_size=30, n_features=4)
    detector.fit(X_train)
    return detector


class TestFitAndScore:
    def test_fit_produces_fitted_state(self, trained_detector):
        assert trained_detector._fitted is True
        assert trained_detector.lstm._fitted is True
        assert trained_detector.iforest._fitted is True

    def test_score_normal_returns_result(self, trained_detector):
        X_normal = make_normal_windows(n=1, window_size=30, n_features=4)
        result = trained_detector.score(X_normal)
        assert isinstance(result, AnomalyResult)
        assert 0.0 <= result.ensemble_score <= 1.0
        assert result.inference_time_ms > 0

    def test_anomalous_window_scores_higher(self, trained_detector):
        X_normal = make_normal_windows(n=5, window_size=30, n_features=4)
        X_anomaly = make_anomalous_window(window_size=30, n_features=4)

        normal_scores = [trained_detector.score(X_normal[i:i+1]).ensemble_score for i in range(5)]
        anomaly_score = trained_detector.score(X_anomaly).ensemble_score

        avg_normal = sum(normal_scores) / len(normal_scores)
        assert anomaly_score > avg_normal, (
            f"Anomaly score {anomaly_score} not > avg normal score {avg_normal}"
        )

    def test_2d_input_auto_batch(self, trained_detector):
        X_2d = make_normal_windows(n=1, window_size=30, n_features=4)[0]  # (30, 4)
        assert X_2d.ndim == 2
        result = trained_detector.score(X_2d)
        assert isinstance(result, AnomalyResult)

    def test_triggered_models_subset_of_valid(self, trained_detector):
        X = make_normal_windows(n=1, window_size=30, n_features=4)
        result = trained_detector.score(X)
        valid = {"lstm", "iforest"}
        assert set(result.triggered_models).issubset(valid)


class TestVotingStrategies:
    def _make_detector(self, agreement):
        config = TrainingConfig(
            window_size=30, lstm_hidden_dim=16, lstm_layers=1,
            lstm_epochs=3, lstm_batch_size=16,
            iforest_n_estimators=50, anomaly_agreement=agreement,
        )
        d = EnsembleDetector(config)
        d.fit(make_normal_windows(n=150, window_size=30, n_features=4))
        return d

    def test_both_strategy_most_conservative(self):
        d_both = self._make_detector("both")
        d_either = self._make_detector("either")
        X_anomaly = make_anomalous_window(window_size=30, n_features=4)
        # "either" should detect at least as many anomalies as "both"
        result_both = d_both.score(X_anomaly)
        result_either = d_either.score(X_anomaly)
        assert result_either.ensemble_score >= result_both.ensemble_score - 0.01


class TestSaveLoad:
    def test_save_and_load_preserves_scores(self, trained_detector):
        X = make_normal_windows(n=5, window_size=30, n_features=4)
        scores_before = [trained_detector.score(X[i:i+1]).ensemble_score for i in range(5)]

        with tempfile.TemporaryDirectory() as tmpdir:
            trained_detector.save(tmpdir)

            # Verify expected files exist
            assert os.path.exists(os.path.join(tmpdir, "lstm_autoencoder.pt"))
            assert os.path.exists(os.path.join(tmpdir, "isolation_forest.joblib"))

            loaded = EnsembleDetector.load(tmpdir)

        scores_after = [loaded.score(X[i:i+1]).ensemble_score for i in range(5)]

        for before, after in zip(scores_before, scores_after):
            assert abs(before - after) < 0.01, (
                f"Score changed after save/load: {before} vs {after}"
            )

    def test_loaded_detector_is_fitted(self, trained_detector):
        with tempfile.TemporaryDirectory() as tmpdir:
            trained_detector.save(tmpdir)
            loaded = EnsembleDetector.load(tmpdir)
        assert loaded._fitted is True


class TestEdgeCases:
    def test_unfitted_raises_runtime_error(self):
        config = TrainingConfig(window_size=30)
        d = EnsembleDetector(config)
        X = make_normal_windows(n=1, window_size=30, n_features=4)
        with pytest.raises(RuntimeError, match="not fitted"):
            d.score(X)

    def test_wrong_ndim_raises_value_error(self):
        config = TrainingConfig(window_size=30, lstm_hidden_dim=16, lstm_epochs=3, iforest_n_estimators=50)
        d = EnsembleDetector(config)
        d.fit(make_normal_windows(n=100, window_size=30, n_features=4))
        with pytest.raises((ValueError, RuntimeError)):
            d.score(np.ones((4,)))  # 1D input
