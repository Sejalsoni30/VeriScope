"""Google Fact Check Tools API integration (Step 11).

Reads ``GOOGLE_FACTCHECK_API_KEY`` strictly from environment variables / `.env`.
Degrades gracefully when the key is missing or the API quota is unavailable so
the rest of VeriScope continues working uninterrupted.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

FACTCHECK_ENDPOINT = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def extract_query_from_text(text: str, max_words: int = 12) -> str:
    """Create a concise claim query string suitable for the Fact Check API."""
    cleaned = " ".join((text or "").split())
    words = cleaned.split(" ")[:max_words]
    return " ".join(words).strip()


def search_fact_checks(
    query: str,
    api_key: str | None = None,
    language_code: str | None = None,
    page_size: int = 5,
    timeout: int = 8,
) -> dict[str, Any]:
    """Query Google Fact Check Tools API for matching fact-check reviews.

    Returns a dictionary containing ``status``, ``query``, and ``matches``.
    Never logs or returns the API key.
    """
    short_query = extract_query_from_text(query)
    if not short_query:
        return {"status": "empty_query", "query": "", "matches": []}

    key = api_key if api_key is not None else os.getenv("GOOGLE_FACTCHECK_API_KEY", "")
    if not key or "your_google_factcheck_api_key" in key:
        return {
            "status": "api_key_missing",
            "query": short_query,
            "matches": [],
            "message": (
                "Set GOOGLE_FACTCHECK_API_KEY in .env to enable live fact-check cross-referencing."
            ),
        }

    params: dict[str, Any] = {
        "query": short_query,
        "key": key,
        "pageSize": page_size,
    }
    if language_code in {"en", "hi"}:
        params["languageCode"] = language_code

    try:
        response = requests.get(FACTCHECK_ENDPOINT, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        logger.warning("Fact Check API request failed: %s", exc)
        return {
            "status": "error",
            "query": short_query,
            "matches": [],
            "message": "Fact-check lookup temporarily unavailable.",
        }

    matches: list[dict[str, Any]] = []
    for claim in payload.get("claims", []):
        claim_text = claim.get("text", "")
        claimant = claim.get("claimant", "")
        for review in claim.get("claimReview", []):
            publisher = review.get("publisher", {})
            matches.append(
                {
                    "claim_text": claim_text,
                    "claimant": claimant,
                    "publisher_name": publisher.get("name", "Unknown"),
                    "publisher_site": publisher.get("site", ""),
                    "title": review.get("title", ""),
                    "rating": review.get("textualRating", "Unrated"),
                    "url": review.get("url", ""),
                    "review_date": review.get("reviewDate", ""),
                }
            )

    return {
        "status": "ok",
        "query": short_query,
        "matches": matches[:page_size],
    }
