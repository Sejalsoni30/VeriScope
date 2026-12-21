"""Hindi / Hinglish language detection and XLM-RoBERTa helper (Step 9)."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from veriscope.cleaning import clean_text
from veriscope.config import EXTERNAL_DATA_DIR, MODELS_DIR, REPORTS_DIR, SEED
from veriscope.data import LABEL2ID, stratified_split

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# High-frequency Romanized Hindi function words used for lightweight Hinglish routing
# (avoiding tokens that collide with common English words like "the", "par", "me")
HINGLISH_MARKERS: set[str] = {
    "hai", "hain", "nahi", "nahin", "kya", "mein", "kar", "karna", "kiya",
    "hoga", "hogi", "gaya", "gayi", "aur", "bhi", "woh", "yeh",
    "sarkar", "desh", "sach", "jhoot", "khabar", "aaj", "kal",
    "daava", "raha", "rahi", "rahe", "tha", "thi", "ka", "ki", "ke",
    "se", "ko", "ne", "bahut", "wala", "wali", "abhi", "yahan", "wahan",
}


def detect_language(text: str) -> str:
    """Detect script/language cheaply for routing between DistilBERT and XLM-R.

    Returns:
        ``"hi"`` for Devanagari Hindi, ``"hinglish"`` for Romanized Hindi/code-mixed
        text, or ``"en"`` otherwise.
    """
    if not isinstance(text, str) or not text.strip():
        return "en"

    if DEVANAGARI_RE.search(text):
        return "hi"

    tokens = re.findall(r"[a-z]+", text.lower())
    if not tokens:
        return "en"

    marker_hits = sum(1 for tok in tokens if tok in HINGLISH_MARKERS)
    if marker_hits >= 2 or (len(tokens) <= 10 and marker_hits >= 1):
        return "hinglish"
    return "en"


def load_hinglish_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the hand-built Hindi/Hinglish dataset (50-100+ rows).

    Expected CSV columns: ``text``, ``label`` (``REAL``/``FAKE`` or ``0``/``1``),
    and optional ``language`` (``hi``/``hinglish``) and ``source``.
    """
    path = Path(csv_path) if csv_path else EXTERNAL_DATA_DIR / "hinglish_news.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Hindi/Hinglish dataset not found at {path}. "
            "See data/external/hinglish_README.md for the required CSV schema."
        )

    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("hinglish_news.csv must contain 'text' and 'label' columns.")

    def _norm_label(val: object) -> int:
        s = str(val).strip().upper()
        if s in LABEL2ID:
            return LABEL2ID[s]
        if s in {"0", "1"}:
            return int(s)
        raise ValueError(f"Invalid label {val!r}; expected REAL/FAKE or 0/1.")

    out = df.copy()
    out["label"] = out["label"].map(_norm_label).astype(int)
    out["text_clean"] = out["text"].map(lambda s: clean_text(str(s), remove_leakage_signals=True))
    if "language" not in out.columns:
        out["language"] = out["text_clean"].map(detect_language)
    return out


def run_xlmr_training(
    csv_path: Path | None = None,
    push_to_hub_repo: str | None = None,
    seed: int = SEED,
) -> dict[str, object]:
    """Fine-tune ``xlm-roberta-base`` on the hand-built Hindi/Hinglish split."""
    from veriscope.train_transformer import TransformerTrainConfig, train_transformer

    df = load_hinglish_dataset(csv_path=csv_path)
    train_df, val_df, test_df = stratified_split(
        df, label_col="label", val_size=0.15, test_size=0.15, seed=seed
    )
    cfg = TransformerTrainConfig(
        model_name="xlm-roberta-base",
        output_dir=str(MODELS_DIR / "xlmr_hinglish"),
        epochs=4,
        batch_size=8,
        seed=seed,
        push_to_hub_repo=push_to_hub_repo,
    )
    return train_transformer(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        cfg=cfg,
        report_path=REPORTS_DIR / "xlmr_results.json",
    )
