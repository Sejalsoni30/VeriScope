"""Live RSS news feed monitor and scheduled scoring (Step 12).

Pulls latest headlines from public RSS feeds (BBC, The Hindu, NDTV, Reuters-mirror),
scores them with ``VeriScopePredictor``, and persists results in SQLite for RQ5
(real-world headlines vs benchmark data) and the Streamlit live dashboard.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

from veriscope.inference import VeriScopePredictor
from veriscope.storage import VeriScopeStore

logger = logging.getLogger(__name__)

DEFAULT_RSS_FEEDS: dict[str, str] = {
    "BBC World": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "The Hindu": "https://www.thehindu.com/news/national/feeder/default.rss",
    "NDTV Top Stories": "https://feeds.feedburner.com/ndtvnews-top-stories",
    "Reuters (Google News)": (
        "https://news.google.com/rss/search?"
        "q=when:24h+allinurl:reuters.com&hl=en-US&gl=US&ceid=US:en"
    ),
}


def compute_item_hash(source_name: str, title: str, url: str) -> str:
    """Stable SHA-256 deduplication key for an RSS item."""
    raw = f"{source_name}|{title.strip().lower()}|{url.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def fetch_rss_entries(
    feeds: dict[str, str] | None = None,
    max_per_feed: int = 10,
) -> list[dict[str, str]]:
    """Fetch latest headline entries across configured RSS feeds."""
    import feedparser

    feed_map = feeds or DEFAULT_RSS_FEEDS
    collected: list[dict[str, str]] = []

    for source_name, feed_url in feed_map.items():
        try:
            parsed = feedparser.parse(feed_url)
            for entry in parsed.entries[:max_per_feed]:
                title = str(entry.get("title", "")).strip()
                link = str(entry.get("link", "")).strip()
                published = str(entry.get("published", "")).strip()
                summary = str(entry.get("summary", "")).strip()
                if title and link:
                    collected.append(
                        {
                            "source_name": source_name,
                            "title": title,
                            "summary": summary,
                            "url": link,
                            "published_at": published,
                        }
                    )
        except Exception as exc:
            logger.warning("Failed to fetch RSS feed %s (%s): %s", source_name, feed_url, exc)
    return collected


def refresh_feed_once(
    predictor: VeriScopePredictor,
    store: VeriScopeStore,
    feeds: dict[str, str] | None = None,
    max_per_feed: int = 10,
) -> dict[str, int]:
    """Fetch, score, and store unseen RSS headlines in SQLite."""
    entries = fetch_rss_entries(feeds=feeds, max_per_feed=max_per_feed)
    new_count = 0
    flagged_count = 0

    for entry in entries:
        item_hash = compute_item_hash(entry["source_name"], entry["title"], entry["url"])
        text_to_score = (
            f"{entry['title']}. {entry['summary']}".strip()
            if entry["summary"]
            else entry["title"]
        )
        pred = predictor.predict(text_to_score, include_explanation=False)

        inserted = store.upsert_feed_item(
            {
                "item_hash": item_hash,
                "source_name": entry["source_name"],
                "title": entry["title"],
                "url": entry["url"],
                "published_at": entry["published_at"],
                "label": pred["label"],
                "confidence": pred["confidence"],
                "prob_fake": pred["prob_fake"],
                "language": pred["language"],
                "model_backend": pred["model_backend"],
            }
        )
        if inserted:
            new_count += 1
            if pred["label"] == "FAKE":
                flagged_count += 1

    return {"fetched": len(entries), "new_saved": new_count, "new_flagged_fake": flagged_count}


def start_background_scheduler(
    predictor: VeriScopePredictor,
    store: VeriScopeStore,
    interval_minutes: int | None = None,
) -> Any:
    """Start a periodic APScheduler job polling RSS feeds."""
    from apscheduler.schedulers.background import BackgroundScheduler

    minutes = interval_minutes or int(os.getenv("FEED_POLL_INTERVAL_MINUTES", "30"))
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        refresh_feed_once,
        trigger="interval",
        minutes=max(1, minutes),
        kwargs={"predictor": predictor, "store": store},
        id="veriscope_rss_refresh",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("Started RSS monitor scheduler (every %d min).", minutes)
    return scheduler


def main() -> None:
    """Run a single RSS refresh cycle from the CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    predictor = VeriScopePredictor()
    store = VeriScopeStore()
    stats = refresh_feed_once(predictor, store)
    logger.info("RSS refresh summary: %s", stats)


if __name__ == "__main__":
    main()
