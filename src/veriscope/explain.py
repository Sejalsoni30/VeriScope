"""Explainability (LIME / SHAP / linear fallback) and error analysis (Step 7).

Returns influential word/token weights in a uniform structure consumed by
the FastAPI backend (Step 13) and Streamlit highlighted-text UI (Step 14).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
WORD_RE = re.compile(r"[A-Za-z0-9\u0900-\u097F']+")


def explain_with_lime(
    text: str,
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    num_features: int = 10,
    num_samples: int = 200,
) -> list[dict[str, Any]]:
    """Explain a single prediction using LIME Text Explainer.

    Positive weights push toward FAKE (class 1); negative weights push toward REAL (class 0).
    """
    from lime.lime_text import LimeTextExplainer

    explainer = LimeTextExplainer(class_names=["REAL", "FAKE"], random_state=42)
    explanation = explainer.explain_instance(
        text_instance=text,
        classifier_fn=predict_proba_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=[1],
    )
    return [
        {
            "token": str(tok),
            "weight": round(float(weight), 4),
            "direction": "FAKE" if weight > 0 else "REAL",
        }
        for tok, weight in explanation.as_list(label=1)
    ]


def explain_with_shap(
    text: str,
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    max_tokens: int = 10,
) -> list[dict[str, Any]]:
    """Explain a single prediction using SHAP's text masker."""
    import shap

    masker = shap.maskers.Text(r"\W+")
    explainer = shap.Explainer(predict_proba_fn, masker, output_names=["REAL", "FAKE"])
    shap_values = explainer([text])
    tokens = list(shap_values.data[0])
    weights = np.asarray(shap_values.values[0, :, 1], dtype=float)

    items = [
        {
            "token": str(tok).strip(),
            "weight": round(float(w), 4),
            "direction": "FAKE" if w > 0 else "REAL",
        }
        for tok, w in zip(tokens, weights)
        if str(tok).strip()
    ]
    items.sort(key=lambda d: abs(d["weight"]), reverse=True)
    return items[:max_tokens]


def explain_linear_pipeline(
    text: str,
    pipeline: Any,
    text_col: str = "text_clean",
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Exact fast token-contribution explanation for TF-IDF + LogisticRegression."""
    try:
        features = pipeline.named_steps["features"]
        clf = pipeline.named_steps["clf"]
        tfidf = features.named_transformers_["tfidf"]
        coef = clf.coef_[0]
    except Exception:
        return []

    vec = tfidf.transform([text])
    feature_names = tfidf.get_feature_names_out()
    contributions = []
    for idx, val in zip(vec.indices, vec.data):
        weight = float(val * coef[idx])
        contributions.append(
            {
                "token": str(feature_names[idx]),
                "weight": round(weight, 4),
                "direction": "FAKE" if weight > 0 else "REAL",
            }
        )
    contributions.sort(key=lambda d: abs(d["weight"]), reverse=True)
    return contributions[:top_k]


def explain_leave_one_out(
    text: str,
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    top_k: int = 10,
    max_words: int = 40,
) -> list[dict[str, Any]]:
    """Lightweight model-agnostic fallback when LIME/SHAP are not installed."""
    words = WORD_RE.findall(text)[:max_words]
    if not words:
        return []

    base_prob = float(predict_proba_fn([text])[0, 1])
    unique_words = list(dict.fromkeys(w for w in words if len(w) > 2))[:25]
    if not unique_words:
        return []

    perturbed = [
        re.sub(rf"\b{re.escape(w)}\b", "", text, flags=re.IGNORECASE)
        for w in unique_words
    ]
    probs = predict_proba_fn(perturbed)[:, 1]
    items = [
        {
            "token": w,
            "weight": round(float(base_prob - p), 4),
            "direction": "FAKE" if (base_prob - p) > 0 else "REAL",
        }
        for w, p in zip(unique_words, probs)
    ]
    items.sort(key=lambda d: abs(d["weight"]), reverse=True)
    return items[:top_k]


def explain_text(
    text: str,
    predict_proba_fn: Callable[[list[str]], np.ndarray],
    pipeline: Any | None = None,
    method: str = "auto",
    top_k: int = 10,
) -> tuple[str, list[dict[str, Any]]]:
    """Unified explainer returning ``(method_used, token_attributions)``."""
    if method == "lime":
        return "lime", explain_with_lime(text, predict_proba_fn, num_features=top_k)
    if method == "shap":
        return "shap", explain_with_shap(text, predict_proba_fn, max_tokens=top_k)

    if pipeline is not None:
        linear_items = explain_linear_pipeline(text, pipeline, top_k=top_k)
        if linear_items:
            return "linear_tfidf", linear_items

    try:
        return "lime", explain_with_lime(text, predict_proba_fn, num_features=top_k)
    except Exception:
        return "leave_one_out", explain_leave_one_out(text, predict_proba_fn, top_k=top_k)


def export_error_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob_fake: np.ndarray,
    text_col: str = "text_clean",
    n_samples: int = 10,
    out_path: Path | None = None,
) -> pd.DataFrame:
    """Export the top ``n_samples`` highest-confidence misclassified examples."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob_fake = np.asarray(y_prob_fake, dtype=float)
    y_pred = (y_prob_fake >= 0.5).astype(int)
    conf = np.where(y_pred == 1, y_prob_fake, 1.0 - y_prob_fake)

    work = df.copy().reset_index(drop=True)
    work["true_label"] = np.where(y_true == 1, "FAKE", "REAL")
    work["pred_label"] = np.where(y_pred == 1, "FAKE", "REAL")
    work["prob_fake"] = np.round(y_prob_fake, 4)
    work["confidence"] = np.round(conf, 4)
    work["error_type"] = np.where(
        (y_true == 0) & (y_pred == 1),
        "false_positive",
        np.where((y_true == 1) & (y_pred == 0), "false_negative", "correct"),
    )

    errors = work[work["error_type"] != "correct"].sort_values("confidence", ascending=False)
    cols = [
        c
        for c in ("true_label", "pred_label", "error_type", "prob_fake", "confidence", text_col)
        if c in work.columns
    ]
    sample = errors.head(n_samples)[cols].copy()
    sample[text_col] = sample[text_col].astype(str).str.slice(0, 320)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".md":
            out_path.write_text(sample.to_markdown(index=False) + "\n", encoding="utf-8")
        else:
            sample.to_csv(out_path, index=False)

    return sample
