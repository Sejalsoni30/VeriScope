"""Unit tests for SQLite logging and RSS feed deduplication/scoring."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from veriscope.feed_monitor import compute_item_hash, refresh_feed_once
from veriscope.inference import VeriScopePredictor
from veriscope.storage import VeriScopeStore


def test_store_prediction_and_feedback_roundtrip(tmp_path) -> None:
    store = VeriScopeStore(db_path=tmp_path / "test.db")
    pred_id = store.log_prediction(
        input_type="text",
        text_preview="Official ministry report confirms policy update.",
        result={
            "label": "REAL",
            "confidence": 0.78,
            "prob_fake": 0.22,
            "language": "en",
            "model_backend": "unit_test",
            "highlights": [],
        },
    )
    fb_id = store.log_feedback(prediction_id=pred_id, is_correct=True, comment="Looks accurate")
    assert pred_id >= 1
    assert fb_id >= 1

    stats = store.summary_stats()
    assert stats["predictions_logged"] == 1
    assert stats["feedback_total"] == 1
    assert stats["feedback_correct"] == 1


def test_store_feedback_rejects_unknown_prediction(tmp_path) -> None:
    store = VeriScopeStore(db_path=tmp_path / "test.db")
    with pytest.raises(ValueError):
        store.log_feedback(prediction_id=999, is_correct=False)


def test_refresh_feed_deduplicates_items(tmp_path) -> None:
    store = VeriScopeStore(db_path=tmp_path / "test.db")
    predictor = VeriScopePredictor(allow_demo_fallback=True)
    fake_entries = [
        {
            "source_name": "BBC World",
            "title": "Official report released on climate summit",
            "summary": "According to officials data shows progress.",
            "url": "https://example.com/bbc/1",
            "published_at": "2026-01-01",
        }
    ]
    h1 = compute_item_hash("BBC World", "A", "https://x")
    h2 = compute_item_hash("BBC World", "a", "https://x")
    assert h1 == h2

    with patch("veriscope.feed_monitor.fetch_rss_entries", return_value=fake_entries):
        first = refresh_feed_once(predictor, store)
        second = refresh_feed_once(predictor, store)

    assert first["new_saved"] == 1
    assert second["new_saved"] == 0
    assert len(store.list_feed_items()) == 1
