"""Unit tests for evaluation metrics, calibration, and comparison tables."""

from __future__ import annotations

import numpy as np

from veriscope.evaluate import (
    build_comparison_table,
    compute_ece,
    compute_full_metrics,
    fit_temperature_scaling,
)


def test_compute_ece_perfect_predictions_near_zero() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.05, 0.05, 0.95, 0.95])
    assert compute_ece(y_true, y_prob, n_bins=5) <= 0.06


def test_compute_full_metrics_keys_and_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.85, 0.9])
    metrics = compute_full_metrics(y_true, y_prob)
    assert metrics["accuracy"] == 1.0
    assert metrics["f1_macro"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert 0.0 <= metrics["brier_score"] < 0.05
    assert 0.0 <= metrics["ece"] <= 0.2


def test_fit_temperature_scaling_returns_positive_t() -> None:
    logits = np.array([-4.0, -3.0, 3.0, 4.0])
    y_true = np.array([0, 0, 1, 1])
    temp = fit_temperature_scaling(logits, y_true)
    assert 0.25 <= temp <= 5.0


def test_build_comparison_table_computes_drop() -> None:
    df = build_comparison_table(
        [
            {
                "model": "tfidf_logreg",
                "isot_test": {"accuracy": 0.95, "f1_macro": 0.94, "roc_auc": 0.98, "ece": 0.03},
                "liar_cross": {"accuracy": 0.56, "f1_macro": 0.54, "roc_auc": 0.58},
            }
        ]
    )
    assert len(df) == 1
    assert df.loc[0, "f1_drop_isot_to_liar"] == 0.4
