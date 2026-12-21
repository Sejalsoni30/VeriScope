"""Streamlit frontend for VeriScope (Step 14).

Calls the FastAPI backend configured via ``API_BASE_URL`` (default http://localhost:8000).
Provides:
    - Text or URL article analysis with REAL / FAKE / UNCERTAIN verdict badge
    - Highlighted influential words (positive -> FAKE, negative -> REAL)
    - Matching Google Fact Check Tools links
    - Live RSS Feed Monitor dashboard with flagged-item filter & refresh
    - User feedback buttons (Correct / Incorrect) logged to SQLite
    - Persistent assistive-tool disclaimer

Run locally (with FastAPI running on port 8000):
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import os
import re
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="VeriScope — Misinformation Analyzer", page_icon="🔍", layout="wide")


def _api_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def _api_post(
    path: str,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    resp = requests.post(f"{API_BASE_URL}{path}", json=json_body, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _render_highlights(text: str, highlights: list[dict[str, Any]]) -> str:
    """Safely HTML-escape text and wrap influential tokens with color highlights."""
    escaped = html.escape(text[:1200])
    if not highlights:
        box = "line-height:1.7; padding:10px; border:1px solid #ddd; border-radius:6px;"
        return f"<div style='{box}'>{escaped}</div>"

    sorted_hl = sorted(highlights, key=lambda h: len(h["token"]), reverse=True)
    for item in sorted_hl:
        tok = re.escape(html.escape(item["token"]))
        if not tok:
            continue
        weight = abs(float(item["weight"]))
        alpha = min(0.75, max(0.18, weight * 1.4))
        rgb = "220, 53, 69" if item["direction"] == "FAKE" else "40, 167, 69"
        color = f"rgba({rgb}, {alpha:.2f})"
        label = html.escape(f"{item['direction']} ({item['weight']:+.3f})")
        span_style = f"background:{color}; padding:1px 4px; border-radius:3px;"
        escaped = re.sub(
            rf"\b({tok})\b",
            rf"<span title='{label}' style='{span_style}'>\1</span>",
            escaped,
            flags=re.IGNORECASE,
        )
    box = "line-height:1.8; padding:12px; border:1px solid #ddd; border-radius:6px;"
    return f"<div style='{box}'>{escaped}</div>"


def _render_verdict(result: dict[str, Any]) -> None:
    label = result["label"]
    conf = result["confidence"] * 100
    badge_colors = {"REAL": "#2b8a3e", "FAKE": "#c92a2a", "UNCERTAIN": "#e67700"}
    color = badge_colors.get(label, "#495057")

    banner_style = (
        f"padding:14px 18px; border-radius:10px; background:{color}; "
        "color:white; margin-bottom:12px;"
    )
    st.markdown(
        f"""
        <div style="{banner_style}">
            <span style="font-size:1.5rem; font-weight:700;">Verdict: {label}</span>
            <span style="float:right; font-size:1.1rem;">Confidence: {conf:.1f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if result.get("model_backend") == "untrained_heuristic_demo":
        st.info(
            "Running in **demo fallback mode** (no trained weights found in `models/` yet). "
            "Train models in Steps 3–5/9 for real predictions."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("P(REAL)", f"{result['prob_real'] * 100:.1f}%")
    c2.metric("P(FAKE)", f"{result['prob_fake'] * 100:.1f}%")
    c3.metric("Language", result.get("language", "en").upper())
    c4.metric("Explainer", result.get("explainer", "none"))

    backend_name = result.get("model_backend")
    abstain_at = result.get("uncertain_threshold")
    st.caption(f"Backend: `{backend_name}` | Abstain below `{abstain_at}`")

    if result.get("article_title"):
        st.markdown(f"**Extracted Title:** {result['article_title']}")

    st.subheader("Influential Words")
    st.caption("Red highlights push toward **FAKE**; green highlights push toward **REAL**.")
    hl_html = _render_highlights(result.get("cleaned_preview", ""), result.get("highlights", []))
    st.markdown(hl_html, unsafe_allow_html=True)

    fc = result.get("fact_checks")
    st.subheader("Google Fact Check Matches")
    if not fc:
        st.write("Fact-check lookup was skipped.")
    elif fc.get("status") != "ok":
        st.info(fc.get("message") or f"Fact-check status: {fc.get('status')}")
    elif not fc.get("matches"):
        st.write("No matching published fact-checks found for this query.")
    else:
        for m in fc["matches"]:
            with st.container(border=True):
                st.markdown(f"**{m['publisher_name']}** — Rating: `{m['rating']}`")
                st.write(m.get("claim_text") or m.get("title"))
                if m.get("url"):
                    st.markdown(f"[View Fact Check]({m['url']})")

    st.subheader("Was this assessment helpful?")
    pred_id = result["prediction_id"]
    b1, b2 = st.columns(2)
    if b1.button("👍 Correct", key=f"fb_ok_{pred_id}"):
        _api_post("/feedback", json_body={"prediction_id": pred_id, "is_correct": True})
        st.success("Thanks! Feedback saved for future retraining.")
    if b2.button("👎 Incorrect", key=f"fb_no_{pred_id}"):
        _api_post("/feedback", json_body={"prediction_id": pred_id, "is_correct": False})
        st.warning("Thanks! Logged as incorrect for error analysis & retraining.")


# --- Header & Persistent Disclaimer ---
st.title("🔍 VeriScope")
st.caption("Real-time, explainable misinformation analysis (English & Hindi/Hinglish)")
st.warning(
    "**Disclaimer:** VeriScope is an assistive research tool, **not** a final fact-checker. "
    "Predictions can be wrong on satire, opinion, or breaking news. "
    "Always verify with primary sources."
)

# Sidebar backend status
with st.sidebar:
    st.header("System Status")
    try:
        health = _api_get("/health")
        st.success("API Online")
        st.write(f"**EN Model:** `{health.get('en_backend')}`")
        st.write(f"**Multi Model:** `{health.get('multi_backend')}`")
        st.write(f"**UNCERTAIN <** `{health.get('uncertain_threshold')}`")
    except Exception as exc:
        st.error(f"Cannot reach API at `{API_BASE_URL}`")
        st.caption(str(exc))

tab_analyze, tab_feed, tab_stats = st.tabs(
    ["📝 Analyze Text / URL", "📡 Live RSS Monitor", "📊 Logs & Stats"]
)

with tab_analyze:
    mode = st.radio("Input type", ["Paste text / headline", "News article URL"], horizontal=True)
    include_fc = st.checkbox("Cross-check with Google Fact Check Tools API", value=True)

    if mode == "Paste text / headline":
        user_text = st.text_area("Paste news text (English, Hindi, or Hinglish)", height=160)
        if st.button("Analyze Text", type="primary"):
            if len(user_text.strip()) < 10:
                st.error("Please enter at least 10 characters.")
            else:
                with st.spinner("Analyzing..."):
                    try:
                        res = _api_post(
                            "/predict",
                            json_body={
                                "text": user_text,
                                "include_explanation": True,
                                "include_fact_checks": include_fc,
                            },
                        )
                        st.session_state["last_result"] = res
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")
    else:
        user_url = st.text_input("Article URL (https://...)")
        if st.button("Extract & Analyze URL", type="primary"):
            if not user_url.strip():
                st.error("Please paste a valid http/https news URL.")
            else:
                with st.spinner("Extracting article and analyzing..."):
                    try:
                        res = _api_post(
                            "/predict_url",
                            json_body={
                                "url": user_url.strip(),
                                "include_explanation": True,
                                "include_fact_checks": include_fc,
                            },
                        )
                        st.session_state["last_result"] = res
                    except Exception as exc:
                        st.error(f"URL analysis failed: {exc}")

    if "last_result" in st.session_state:
        st.divider()
        _render_verdict(st.session_state["last_result"])

with tab_feed:
    f1, f2, f3 = st.columns([2, 2, 1])
    label_opt = f1.selectbox("Filter by verdict", ["ALL", "FAKE", "UNCERTAIN", "REAL"])
    limit_opt = f2.slider("Max headlines", min_value=10, max_value=100, value=30, step=10)
    if f3.button("🔄 Refresh Feeds"):
        with st.spinner("Pulling latest RSS headlines..."):
            try:
                stats = _api_post("/feed/refresh", params={"max_per_feed": 10})
                st.success(
                    f"Fetched {stats['fetched']} headlines | "
                    f"{stats['new_saved']} new | {stats['new_flagged_fake']} flagged FAKE"
                )
            except Exception as exc:
                st.error(f"Refresh failed: {exc}")

    try:
        params: dict[str, Any] = {"limit": limit_opt}
        if label_opt != "ALL":
            params["label"] = label_opt
        feed_data = _api_get("/feed", params=params)
        items = feed_data.get("items", [])
        if not items:
            st.info("No RSS items logged yet. Click **Refresh Feeds** to score live headlines.")
        else:
            for item in items:
                icon = {"FAKE": "🔴", "UNCERTAIN": "🟡", "REAL": "🟢"}.get(item["label"], "⚪")
                with st.container(border=True):
                    st.markdown(
                        f"{icon} **{item['label']}** ({item['confidence'] * 100:.1f}%) — "
                        f"[{item['title']}]({item['url']})"
                    )
                    ts = item.get("published_at") or item["fetched_at"]
                    st.caption(f"{item['source_name']} | Lang: {item['language']} | {ts}")
    except Exception as exc:
        st.error(f"Failed to load live feed: {exc}")

with tab_stats:
    try:
        summary = _api_get("/metrics/summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predictions Logged", summary.get("predictions_logged", 0))
        c2.metric("User Feedback", summary.get("feedback_total", 0))
        c3.metric("Marked Correct", summary.get("feedback_correct", 0))
        c4.metric("RSS Items Scored", summary.get("feed_items_total", 0))
        st.json(summary)
    except Exception as exc:
        st.error(f"Could not fetch stats: {exc}")
