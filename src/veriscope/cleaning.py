"""Text cleaning and dataset-leakage removal utilities for VeriScope.

ISOT (and similar news benchmarks) contain strong source-level shortcuts
such as ``WASHINGTON (Reuters) - `` datelines, wire-agency tags, dates,
URLs, and blog image credits. Leaving these in causes classifiers to
memorize *publisher identity* instead of *misinformation signals* (RQ3).

All cleaning rules are grouped explicitly so Step 2 (EDA) can audit hit
counts and Step 8 (ablations) can toggle leakage removal on vs. off.
"""

from __future__ import annotations

import html
import re
from typing import Iterable

# --- Compiled leakage-removal patterns (applied in order) ---

# HTML tags (e.g., <br>, <a href="...">)
HTML_TAG_RE = re.compile(r"<[^>]+>")

# URLs, shortened links, and Twitter media links
URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+|t\.co/\S+)",
    flags=re.IGNORECASE,
)

# Email addresses
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

# Leading dateline with wire agency, e.g.:
# "WASHINGTON (Reuters) - ", "MOSCOW, Dec 14 (Reuters) — "
DATELINE_AGENCY_RE = re.compile(
    r"^\s*[A-Z][A-Za-z.\s,0-9/]{0,45}"
    r"\((?i:reuters|ap|afp|upi|dpa|tass|xinhua|bloomberg|nyt|bbc|cnn)\)"
    r"\s*[-—–:]?\s*"
)

# Leading ALL-CAPS city/region dateline without parentheses, e.g. "NEW YORK - "
DATELINE_CITY_RE = re.compile(
    r"^\s*[A-Z]{2,}(?:[\s,]+[A-Z.]{2,}){0,4}\s*[-—–]\s*"
)

# Inline wire-agency tags and publisher-watermark phrases
AGENCY_TAG_RE = re.compile(
    r"(?:\((?:reuters|ap|afp|upi|dpa)\)"
    r"|\b(?:reuters|associated\s+press|getty\s+images|21st\s+century\s+wire)\b)",
    flags=re.IGNORECASE,
)

# Common blog/social image-credit artifacts found heavily in ISOT Fake.csv
IMAGE_CREDIT_RE = re.compile(
    r"\b(?:featured\s+image|image|photo)\s+(?:via|by|credit)\s+"
    r"[A-Za-z0-9_./:@-]+(?:\s+[A-Za-z0-9_./:@-]+){0,2}",
    flags=re.IGNORECASE,
)

# Explicit dates:
# - "January 15, 2017", "Jan. 15 2017"
# - "15 January 2017"
# - "2017-01-15", "01/15/2017"
_MONTHS = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)"
)
DATE_RE = re.compile(
    rf"(?:\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{2,4}}\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\.?,?\s+\d{{2,4}}\b"
    r"|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
    r"|\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b)",
    flags=re.IGNORECASE,
)

# Multi-space / control character normalization
MULTISPACE_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")

# Named pattern registry for auditing hit counts in EDA and tests
LEAKAGE_PATTERNS: dict[str, re.Pattern[str]] = {
    "url": URL_RE,
    "email": EMAIL_RE,
    "dateline_agency": DATELINE_AGENCY_RE,
    "dateline_city": DATELINE_CITY_RE,
    "agency_tag": AGENCY_TAG_RE,
    "image_credit": IMAGE_CREDIT_RE,
    "date": DATE_RE,
}


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    return MULTISPACE_RE.sub(" ", text).strip()


def remove_leakage(text: str) -> str:
    """Remove source tags, datelines, dates, URLs, emails, and image credits.

    Args:
        text: Raw article text (optionally title + body).

    Returns:
        Text with benchmark-specific leakage artifacts stripped.
    """
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = EMAIL_RE.sub(" ", cleaned)
    cleaned = DATELINE_AGENCY_RE.sub(" ", cleaned)
    cleaned = DATELINE_CITY_RE.sub(" ", cleaned)
    cleaned = AGENCY_TAG_RE.sub(" ", cleaned)
    cleaned = IMAGE_CREDIT_RE.sub(" ", cleaned)
    cleaned = DATE_RE.sub(" ", cleaned)

    # Second pass catches a city dateline revealed after removing a leading tag.
    cleaned = DATELINE_CITY_RE.sub(" ", cleaned)
    # Remove stray spaces left right before punctuation after stripping tokens.
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return normalize_whitespace(cleaned)


def clean_text(text: str, remove_leakage_signals: bool = True) -> str:
    """Clean raw news text for modeling or inference.

    Args:
        text: Input string.
        remove_leakage_signals: When True (default), strips leakage artifacts.
            Set to False ONLY for the Step 8 leakage ablation experiment.

    Returns:
        Normalized cleaned string.
    """
    if not isinstance(text, str):
        return ""

    if remove_leakage_signals:
        return remove_leakage(text)

    cleaned = html.unescape(text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    return normalize_whitespace(cleaned)


def make_dedup_key(text: str) -> str:
    """Create a canonical key for exact and punctuation-insensitive dedup."""
    if not isinstance(text, str):
        return ""
    lowered = text.lower()
    alnum_only = NON_ALNUM_RE.sub(" ", lowered)
    return normalize_whitespace(alnum_only)


def count_leakage_hits(texts: Iterable[str]) -> dict[str, int]:
    """Count how many documents match each leakage pattern.

    Useful before and after cleaning to verify leakage removal worked.
    """
    counts = {name: 0 for name in LEAKAGE_PATTERNS}
    for raw in texts:
        text = raw if isinstance(raw, str) else ""
        for name, pattern in LEAKAGE_PATTERNS.items():
            if pattern.search(text):
                counts[name] += 1
    return counts
