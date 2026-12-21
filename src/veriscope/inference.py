"""Unified real-time inference engine for VeriScope (Step 10).

Supports:
    - Fine-tuned Hugging Face Transformer (local dir or HF Hub repo ID)
    - Classical scikit-learn pipeline (`models/baseline_logreg.joblib`)
    - Transparent ``UNCERTAIN`` abstention band when confidence < threshold
    - Optional fallback heuristic ONLY if no trained artifact exists yet
      (explicitly marked ``model_backend="untrained_heuristic_demo"`` so users
      are never misled into thinking an untrained fallback is a trained ML model!)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from veriscope.cleaning import clean_text
from veriscope.config import MAX_SEQ_LENGTH, MODELS_DIR, UNCERTAIN_THRESHOLD
from veriscope.explain import explain_text
from veriscope.multilingual import detect_language

logger = logging.getLogger(__name__)

ASSISTIVE_DISCLAIMER = (
    "VeriScope is an assistive research tool, not a final fact-checker. "
    "Always verify claims against primary sources and independent fact-checks."
)


class _HeuristicDemoScorer:
    """Transparent placeholder used ONLY before trained model artifacts exist."""

    FAKE_CUES = {
        "shocking", "secret", "banned", "miracle", "forward", "viral", "breaking",
        "exposed", "conspiracy", "hoax", "proof", "leaked", "urgent", "100%",
        "jhoot", "sach", "daava", "band", "chip", "whatsapp",
    }
    REAL_CUES = {
        "according", "official", "report", "ministry", "statement", "spokesperson",
        "published", "confirmed", "parliament", "court", "survey", "data",
    }

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        out = []
        for text in texts:
            words = set(text.lower().split())
            fake_hits = len(words & self.FAKE_CUES)
            real_hits = len(words & self.REAL_CUES)
            score = 0.5 + 0.14 * (fake_hits - real_hits)
            # Keep scores intentionally moderate so vague inputs trigger UNCERTAIN
            p_fake = float(np.clip(score, 0.18, 0.82))
            out.append([1.0 - p_fake, p_fake])
        return np.asarray(out, dtype=float)


def apply_uncertainty_band(
    prob_fake: float,
    uncertain_threshold: float = UNCERTAIN_THRESHOLD,
) -> tuple[str, float]:
    """Convert P(FAKE) into ``(REAL | FAKE | UNCERTAIN, confidence)``."""
    prob_fake = float(np.clip(prob_fake, 0.0, 1.0))
    prob_real = 1.0 - prob_fake
    confidence = max(prob_fake, prob_real)

    if confidence < uncertain_threshold:
        return "UNCERTAIN", round(confidence, 4)
    label = "FAKE" if prob_fake >= 0.5 else "REAL"
    return label, round(confidence, 4)


class VeriScopePredictor:
    """Loads the best available English and multilingual models and runs inference."""

    def __init__(
        self,
        en_model_path: str | Path | None = None,
        multi_model_path: str | Path | None = None,
        uncertain_threshold: float = UNCERTAIN_THRESHOLD,
        max_length: int = MAX_SEQ_LENGTH,
        allow_demo_fallback: bool = True,
    ) -> None:
        self.uncertain_threshold = float(uncertain_threshold)
        self.max_length = int(max_length)
        self.allow_demo_fallback = allow_demo_fallback

        self.en_backend = "none"
        self.en_model: Any = None
        self.en_tokenizer: Any = None
        self.en_pipeline: Any = None

        self.multi_backend = "none"
        self.multi_model: Any = None
        self.multi_tokenizer: Any = None

        self._load_english_backend(en_model_path)
        self._load_multilingual_backend(multi_model_path)

    def _try_load_transformer(self, source: str | Path) -> tuple[Any, Any] | None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(source))
            model = AutoModelForSequenceClassification.from_pretrained(str(source))
            model.eval()
            return tokenizer, model
        except Exception as exc:
            logger.warning("Could not load transformer from %s: %s", source, exc)
            return None

    def _load_english_backend(self, override: str | Path | None) -> None:
        candidates: list[str | Path] = []
        if override:
            candidates.append(override)
        env_repo = os.getenv("HF_MODEL_REPO_EN")
        local_distil = MODELS_DIR / "distilbert_en" / "best_model"
        if local_distil.exists():
            candidates.append(local_distil)
        if env_repo and "your_" not in env_repo:
            candidates.append(env_repo)

        for cand in candidates:
            loaded = self._try_load_transformer(cand)
            if loaded is not None:
                self.en_tokenizer, self.en_model = loaded
                self.en_backend = f"transformer:{cand}"
                return

        # Fall back to trained classical TF-IDF pipeline if available
        for fname in (
            "baseline_logreg.joblib",
            "baseline_linear_svm.joblib",
            "baseline_multinomial_nb.joblib",
        ):
            pkl_path = MODELS_DIR / fname
            if pkl_path.exists():
                import joblib

                self.en_pipeline = joblib.load(pkl_path)
                self.en_backend = f"classical:{fname}"
                return

        if self.allow_demo_fallback:
            self.en_model = _HeuristicDemoScorer()
            self.en_backend = "untrained_heuristic_demo"
            logger.warning(
                "No trained model found in models/. Using transparent heuristic demo scorer."
            )

    def _load_multilingual_backend(self, override: str | Path | None) -> None:
        candidates: list[str | Path] = []
        if override:
            candidates.append(override)
        local_xlmr = MODELS_DIR / "xlmr_hinglish" / "best_model"
        if local_xlmr.exists():
            candidates.append(local_xlmr)
        env_multi = os.getenv("HF_MODEL_REPO_MULTI")
        if env_multi and "your_" not in env_multi:
            candidates.append(env_multi)

        for cand in candidates:
            loaded = self._try_load_transformer(cand)
            if loaded is not None:
                self.multi_tokenizer, self.multi_model = loaded
                self.multi_backend = f"transformer:{cand}"
                return

    def _predict_transformer_proba(
        self,
        texts: list[str],
        tokenizer: Any,
        model: Any,
    ) -> np.ndarray:
        import torch

        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def _get_scorer(self, language: str) -> tuple[str, Any, Any | None]:
        if language in {"hi", "hinglish"} and self.multi_model is not None:
            return (
                self.multi_backend,
                lambda texts: self._predict_transformer_proba(
                    texts, self.multi_tokenizer, self.multi_model
                ),
                None,
            )
        if self.en_backend.startswith("transformer:"):
            return (
                self.en_backend,
                lambda texts: self._predict_transformer_proba(
                    texts, self.en_tokenizer, self.en_model
                ),
                None,
            )
        if self.en_backend.startswith("classical:"):
            import pandas as pd

            text_col = "text_clean"
            try:
                text_col = self.en_pipeline.named_steps["features"].transformers[0][2]
            except Exception:
                pass
            return (
                self.en_backend,
                lambda texts: self.en_pipeline.predict_proba(pd.DataFrame({text_col: texts})),
                self.en_pipeline,
            )
        if self.en_model is not None:
            return self.en_backend, self.en_model.predict_proba, None
        raise RuntimeError("No inference model available and demo fallback is disabled.")

    def predict(
        self,
        text: str,
        include_explanation: bool = True,
        explain_method: str = "auto",
        top_k_tokens: int = 8,
    ) -> dict[str, Any]:
        """Classify pasted or extracted text and return verdict + highlights."""
        raw_text = (text or "").strip()
        if not raw_text:
            raise ValueError("Input text cannot be empty.")

        cleaned = clean_text(raw_text, remove_leakage_signals=True)
        if not cleaned:
            cleaned = raw_text

        language = detect_language(raw_text)
        backend_name, proba_fn, pipeline = self._get_scorer(language)

        probs = proba_fn([cleaned])[0]
        prob_real, prob_fake = float(probs[0]), float(probs[1])
        label, confidence = apply_uncertainty_band(
            prob_fake=prob_fake,
            uncertain_threshold=self.uncertain_threshold,
        )

        highlights: list[dict[str, Any]] = []
        explainer_used = "none"
        if include_explanation:
            explainer_used, highlights = explain_text(
                text=cleaned,
                predict_proba_fn=proba_fn,
                pipeline=pipeline,
                method=explain_method,
                top_k=top_k_tokens,
            )

        return {
            "label": label,
            "confidence": confidence,
            "prob_real": round(prob_real, 4),
            "prob_fake": round(prob_fake, 4),
            "uncertain_threshold": self.uncertain_threshold,
            "language": language,
            "model_backend": backend_name,
            "explainer": explainer_used,
            "highlights": highlights,
            "cleaned_preview": cleaned[:280],
            "disclaimer": ASSISTIVE_DISCLAIMER,
        }
