"""Integration tests for FastAPI endpoints using httpx ASGITransport and temp SQLite DB.

Works across both older Starlette + httpx 0.28 and latest FastAPI versions.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

import httpx

from api.main import create_app
from veriscope.inference import VeriScopePredictor
from veriscope.storage import VeriScopeStore


class _SyncASGIClient:
    def __init__(self, app: Any) -> None:
        self._app = app

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def _send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self._app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_send())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)


def _make_client(tmp_path) -> _SyncASGIClient:
    app = create_app(
        predictor=VeriScopePredictor(allow_demo_fallback=True),
        store=VeriScopeStore(db_path=tmp_path / "api_test.db"),
    )
    return _SyncASGIClient(app)


def test_health_endpoint(tmp_path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "disclaimer" in body


def test_predict_and_feedback_flow(tmp_path) -> None:
    client = _make_client(tmp_path)
    resp = client.post(
        "/predict",
        json={
            "text": "Shocking viral hoax leaked secret message forward urgent!",
            "include_explanation": True,
            "include_fact_checks": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in {"REAL", "FAKE", "UNCERTAIN"}
    assert body["prediction_id"] >= 1
    assert "assistive" in body["disclaimer"].lower()

    fb = client.post(
        "/feedback",
        json={"prediction_id": body["prediction_id"], "is_correct": True},
    )
    assert fb.status_code == 200
    assert fb.json()["status"] == "recorded"


def test_predict_validates_short_text(tmp_path) -> None:
    client = _make_client(tmp_path)
    resp = client.post("/predict", json={"text": "too short"})
    assert resp.status_code == 422


def test_predict_url_blocks_localhost_ssrf(tmp_path) -> None:
    client = _make_client(tmp_path)
    resp = client.post(
        "/predict_url",
        json={"url": "http://127.0.0.1/secret", "include_fact_checks": False},
    )
    assert resp.status_code == 400


def test_predict_url_success_mocked(tmp_path) -> None:
    client = _make_client(tmp_path)
    mocked = {
        "url": "https://example.com/news-story",
        "title": "Official Economic Report",
        "text": "According to official data confirmed by the ministry spokesperson today.",
        "extractor": "trafilatura",
        "char_count": 72,
    }
    with patch("api.main.extract_article_from_url", return_value=mocked):
        resp = client.post(
            "/predict_url",
            json={"url": "https://example.com/news-story", "include_fact_checks": False},
        )
    assert resp.status_code == 200
    assert resp.json()["article_title"] == "Official Economic Report"


def test_feed_and_metrics_endpoints(tmp_path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/feed?limit=10")
    assert resp.status_code == 200
    assert resp.json()["items"] == []

    stats = client.get("/metrics/summary")
    assert stats.status_code == 200
    assert stats.json()["feed_items_total"] == 0
