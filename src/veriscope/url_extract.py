"""Safe URL article extraction module for VeriScope (Step 10).

Uses ``trafilatura`` as the primary extractor (cleanest free option on Python 3.10–3.12),
with a strict SSRF safety validator blocking non-HTTP schemes, localhost, and private
IP ranges before any outbound request is made.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from html import unescape
from typing import Any
from urllib.parse import urlparse

import requests

ALLOWED_SCHEMES = {"http", "https"}
DEFAULT_TIMEOUT = 10
USER_AGENT = "VeriScopeBot/1.0 (+assistive research tool)"
TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", flags=re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")


def validate_public_url(url: str) -> str:
    """Validate URL format and reject local/private/link-local addresses (SSRF guard)."""
    candidate = (url or "").strip()
    parsed = urlparse(candidate)

    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        raise ValueError("Only http:// and https:// URLs are allowed.")
    if not parsed.hostname:
        raise ValueError("URL must include a valid hostname.")

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "127.0.0.1", "::1"} or hostname.endswith(".local"):
        raise ValueError("Local/internal URLs are blocked for security.")

    # Check literal IP addresses without requiring DNS first
    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("Private/reserved IP addresses are blocked for security.")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
        # Hostname is a domain name — resolve and check resolved IPs
        try:
            infos = socket.getaddrinfo(hostname, None)
            for info in infos:
                addr = ipaddress.ip_address(info[4][0])
                if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
                    raise ValueError("URL resolves to a private/internal IP address.")
        except socket.gaierror:
            # Let downstream HTTP request raise a clean fetch error if unreachable
            pass

    return candidate


def _fallback_extract_html(html_text: str) -> tuple[str, str]:
    """Minimal HTML text fallback when trafilatura is not installed."""
    title_match = TITLE_RE.search(html_text)
    title = unescape(TAG_RE.sub(" ", title_match.group(1))).strip() if title_match else ""
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html_text, flags=re.IGNORECASE | re.DOTALL)
    body = unescape(TAG_RE.sub(" ", body))
    body = re.sub(r"\s+", " ", body).strip()
    return title, body


def extract_article_from_url(url: str, timeout: int = DEFAULT_TIMEOUT) -> dict[str, Any]:
    """Fetch and extract article title and body from a public news URL."""
    safe_url = validate_public_url(url)

    response = requests.get(
        safe_url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    raw_html = response.text

    title = ""
    text = ""
    extractor = "fallback_html"

    try:
        import trafilatura

        extracted = trafilatura.extract(
            raw_html,
            include_comments=False,
            include_tables=False,
            favor_precision=True,
        )
        meta = trafilatura.extract_metadata(raw_html)
        if extracted:
            text = extracted.strip()
            title = (meta.title or "").strip() if meta else ""
            extractor = "trafilatura"
    except ImportError:
        pass

    if not text:
        title, text = _fallback_extract_html(raw_html)

    if len(text) < 40:
        raise ValueError("Could not extract sufficient article text from URL.")

    return {
        "url": safe_url,
        "title": title,
        "text": text,
        "extractor": extractor,
        "char_count": len(text),
    }
