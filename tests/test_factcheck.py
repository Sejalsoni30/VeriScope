"""Unit tests for Google Fact Check Tools API wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from veriscope.factcheck import extract_query_from_text, search_fact_checks


def test_extract_query_limits_words() -> None:
    text = " ".join(f"word{i}" for i in range(25))
    assert len(extract_query_from_text(text, max_words=10).split()) == 10


def test_search_fact_checks_missing_key_graceful() -> None:
    res = search_fact_checks("Sample claim here", api_key="")
    assert res["status"] == "api_key_missing"
    assert res["matches"] == []


@patch("veriscope.factcheck.requests.get")
def test_search_fact_checks_parses_response(mock_get: MagicMock) -> None:
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "claims": [
            {
                "text": "Sample false claim",
                "claimant": "Viral Post",
                "claimReview": [
                    {
                        "publisher": {"name": "Alt News", "site": "altnews.in"},
                        "title": "Fact Check Title",
                        "textualRating": "False",
                        "url": "https://example.org/factcheck",
                        "reviewDate": "2025-01-10",
                    }
                ],
            }
        ]
    }
    mock_get.return_value = mock_resp

    res = search_fact_checks("Sample false claim", api_key="fake-test-key")
    assert res["status"] == "ok"
    assert len(res["matches"]) == 1
    assert res["matches"][0]["rating"] == "False"
    assert res["matches"][0]["publisher_name"] == "Alt News"
