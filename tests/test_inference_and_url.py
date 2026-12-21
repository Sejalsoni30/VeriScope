"""Unit tests for inference, UNCERTAIN band, language detection, and URL SSRF guard."""

from __future__ import annotations

import pytest

from veriscope.inference import VeriScopePredictor, apply_uncertainty_band
from veriscope.multilingual import detect_language
from veriscope.url_extract import validate_public_url


def test_apply_uncertainty_band() -> None:
    assert apply_uncertainty_band(0.52, 0.60)[0] == "UNCERTAIN"
    assert apply_uncertainty_band(0.85, 0.60) == ("FAKE", 0.85)
    assert apply_uncertainty_band(0.15, 0.60) == ("REAL", 0.85)


def test_detect_language_routing() -> None:
    assert detect_language("सरकार ने नई योजना शुरू की") == "hi"
    assert detect_language("Viral video mein daava kiya gaya hai ki yeh sach nahi") == "hinglish"
    assert detect_language("The central bank released its quarterly inflation report.") == "en"


def test_predictor_demo_fallback_returns_expected_schema() -> None:
    predictor = VeriScopePredictor(allow_demo_fallback=True, uncertain_threshold=0.60)
    res = predictor.predict("Shocking secret hoax viral conspiracy leaked urgent!")
    assert res["label"] in {"REAL", "FAKE", "UNCERTAIN"}
    assert 0.0 <= res["confidence"] <= 1.0
    assert "disclaimer" in res
    assert isinstance(res["highlights"], list)


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "ftp://example.com/resource",
    ],
)
def test_validate_public_url_blocks_ssrf_targets(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_public_url(bad_url)


def test_validate_public_url_allows_public_http() -> None:
    assert validate_public_url("https://example.com/article") == "https://example.com/article"
