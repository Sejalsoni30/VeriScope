"""SQLite storage for predictions, user feedback, and live RSS items (Step 12).

Uses parameterized SQL queries exclusively to prevent SQL injection.
Database files (`*.db`, `*.sqlite`) are git-ignored.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from veriscope.config import PROJECT_ROOT


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VeriScopeStore:
    """Thread-safe lightweight SQLite repository for VeriScope runtime data."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.getenv("VERISCOPE_DB_PATH") or (PROJECT_ROOT / "veriscope_logs.db")
        self.db_path = Path(raw_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def init_schema(self) -> None:
        """Create tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    source_url TEXT,
                    text_preview TEXT NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_fake REAL NOT NULL,
                    language TEXT NOT NULL,
                    model_backend TEXT NOT NULL,
                    highlights_json TEXT
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    is_correct INTEGER NOT NULL,
                    user_label TEXT,
                    comment TEXT,
                    FOREIGN KEY (prediction_id) REFERENCES predictions(id)
                );

                CREATE TABLE IF NOT EXISTS feed_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_hash TEXT NOT NULL UNIQUE,
                    source_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    published_at TEXT,
                    fetched_at TEXT NOT NULL,
                    label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    prob_fake REAL NOT NULL,
                    language TEXT NOT NULL,
                    model_backend TEXT NOT NULL
                );
                """
            )

    def log_prediction(
        self,
        input_type: str,
        text_preview: str,
        result: dict[str, Any],
        source_url: str | None = None,
    ) -> int:
        """Persist a prediction and return its integer ``prediction_id``."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    created_at, input_type, source_url, text_preview,
                    label, confidence, prob_fake, language, model_backend, highlights_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    _utc_now_iso(),
                    input_type,
                    source_url,
                    text_preview[:500],
                    result["label"],
                    float(result["confidence"]),
                    float(result["prob_fake"]),
                    result.get("language", "en"),
                    result.get("model_backend", "unknown"),
                    json.dumps(result.get("highlights", [])),
                ),
            )
            return int(cur.lastrowid)

    def log_feedback(
        self,
        prediction_id: int,
        is_correct: bool,
        user_label: str | None = None,
        comment: str | None = None,
    ) -> int:
        """Store user feedback (correct/incorrect) for future retraining."""
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
            if exists is None:
                raise ValueError(f"Prediction id {prediction_id} does not exist.")
            cur = conn.execute(
                """
                INSERT INTO feedback (prediction_id, created_at, is_correct, user_label, comment)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    prediction_id,
                    _utc_now_iso(),
                    1 if is_correct else 0,
                    user_label,
                    (comment or "")[:500],
                ),
            )
            return int(cur.lastrowid)

    def upsert_feed_item(self, item: dict[str, Any]) -> bool:
        """Insert a scored RSS headline if unseen. Returns True if newly inserted."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO feed_items (
                    item_hash, source_name, title, url, published_at, fetched_at,
                    label, confidence, prob_fake, language, model_backend
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["item_hash"],
                    item["source_name"],
                    item["title"],
                    item["url"],
                    item.get("published_at", ""),
                    _utc_now_iso(),
                    item["label"],
                    float(item["confidence"]),
                    float(item["prob_fake"]),
                    item.get("language", "en"),
                    item.get("model_backend", "unknown"),
                ),
            )
            return cur.rowcount > 0

    def list_feed_items(
        self,
        limit: int = 50,
        label_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query scored RSS items newest-first with optional label/source filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if label_filter and label_filter.upper() in {"REAL", "FAKE", "UNCERTAIN"}:
            clauses.append("label = ?")
            params.append(label_filter.upper())
        if source_filter:
            clauses.append("source_name = ?")
            params.append(source_filter)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(max(1, min(limit, 500))))

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT id, source_name, title, url, published_at, fetched_at,
                       label, confidence, prob_fake, language, model_backend
                FROM feed_items
                {where_sql}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def summary_stats(self) -> dict[str, Any]:
        """Return compact counts for dashboard monitoring and RQ5 reporting."""
        with self._connect() as conn:
            pred_total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            fb_total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            fb_correct = conn.execute(
                "SELECT COUNT(*) FROM feedback WHERE is_correct = 1"
            ).fetchone()[0]
            feed_total = conn.execute("SELECT COUNT(*) FROM feed_items").fetchone()[0]
            by_label_rows = conn.execute(
                "SELECT label, COUNT(*) AS cnt FROM feed_items GROUP BY label"
            ).fetchall()
        return {
            "predictions_logged": int(pred_total),
            "feedback_total": int(fb_total),
            "feedback_correct": int(fb_correct),
            "feed_items_total": int(feed_total),
            "feed_by_label": {row["label"]: int(row["cnt"]) for row in by_label_rows},
        }
