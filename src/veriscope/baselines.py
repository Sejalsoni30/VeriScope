"""Classical ML baselines with 5-fold Stratified CV (Step 3).

Models trained on TF-IDF features (fit INSIDE each CV fold via Pipeline
to guarantee zero vectorizer leakage):
    - Logistic Regression (probability-calibrated natively)
    - Linear SVM (CalibratedClassifierCV for calibrated probabilities)
    - Multinomial Naive Bayes

Run after Step 1:
    python -m veriscope.baselines
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from veriscope.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, SEED, ensure_directories

logger = logging.getLogger(__name__)


def build_feature_transformer(
    text_col: str = "text_clean",
    max_features: int = 25000,
    ngram_range: tuple[int, int] = (1, 2),
    metadata_num_cols: list[str] | None = None,
    metadata_cat_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer combining TF-IDF and optional metadata."""
    transformers: list[tuple[str, Any, Any]] = [
        (
            "tfidf",
            TfidfVectorizer(
                max_features=max_features,
                ngram_range=ngram_range,
                sublinear_tf=True,
                min_df=2,
            ),
            text_col,
        )
    ]

    if metadata_num_cols:
        transformers.append(("num", StandardScaler(with_mean=False), metadata_num_cols))
    if metadata_cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), metadata_cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_classical_models(seed: int = SEED) -> dict[str, Any]:
    """Return dictionary of baseline estimators supporting predict_proba."""
    return {
        "logreg": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=seed,
        ),
        "linear_svm": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=seed),
            cv=3,
            method="sigmoid",
        ),
        "multinomial_nb": MultinomialNB(alpha=0.5),
    }


def build_pipeline(
    estimator: Any,
    text_col: str = "text_clean",
    max_features: int = 25000,
    ngram_range: tuple[int, int] = (1, 2),
    metadata_num_cols: list[str] | None = None,
    metadata_cat_cols: list[str] | None = None,
) -> Pipeline:
    """Wrap feature extractor + estimator into one leak-free scikit-learn Pipeline."""
    features = build_feature_transformer(
        text_col=text_col,
        max_features=max_features,
        ngram_range=ngram_range,
        metadata_num_cols=metadata_num_cols,
        metadata_cat_cols=metadata_cat_cols,
    )
    return Pipeline(steps=[("features", features), ("clf", estimator)])


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_prob_fake: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute core binary classification metrics (positive class = FAKE=1)."""
    y_pred = (y_prob_fake >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob_fake))
    else:
        metrics["roc_auc"] = float("nan")
    return {k: round(v, 4) for k, v in metrics.items()}


def train_and_evaluate_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    liar_df: pd.DataFrame | None = None,
    text_col: str = "text_clean",
    max_features: int = 25000,
    cv_folds: int = 5,
    seed: int = SEED,
    save_models: bool = True,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Run 5-fold Stratified CV on train, fit on train, evaluate on val/test/LIAR."""
    ensure_directories()
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = ["accuracy", "f1_macro", "f1", "roc_auc"]
    results: dict[str, Any] = {
        "seed": seed,
        "text_col": text_col,
        "max_features": max_features,
        "cv_folds": cv_folds,
        "models": {},
    }

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()

    for name, estimator in get_classical_models(seed=seed).items():
        logger.info("Running %d-fold CV for %s ...", cv_folds, name)
        pipe = build_pipeline(
            estimator=estimator,
            text_col=text_col,
            max_features=max_features,
        )
        cv_out = cross_validate(
            pipe,
            train_df[[text_col]],
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )

        cv_summary = {
            f"cv_{metric}_mean": round(float(np.mean(cv_out[f"test_{metric}"])), 4)
            for metric in scoring
        }
        cv_summary.update(
            {
                f"cv_{metric}_std": round(float(np.std(cv_out[f"test_{metric}"])), 4)
                for metric in scoring
            }
        )

        # Fit once on full train split for downstream eval and inference
        pipe.fit(train_df[[text_col]], y_train)
        val_probs = pipe.predict_proba(val_df[[text_col]])[:, 1]
        model_entry: dict[str, Any] = {
            "cv": cv_summary,
            "val": evaluate_binary_predictions(y_val, val_probs),
        }

        if test_df is not None:
            test_probs = pipe.predict_proba(test_df[[text_col]])[:, 1]
            model_entry["isot_test"] = evaluate_binary_predictions(
                test_df["label"].to_numpy(), test_probs
            )

        if liar_df is not None:
            # Align column name so the same text-only pipeline scores LIAR directly
            liar_input = pd.DataFrame({text_col: liar_df["text_clean"].fillna("")})
            liar_probs = pipe.predict_proba(liar_input)[:, 1]
            model_entry["liar_cross"] = evaluate_binary_predictions(
                liar_df["label"].to_numpy(), liar_probs
            )

        if save_models:
            joblib.dump(pipe, m_dir / f"baseline_{name}.joblib")

        results["models"][name] = model_entry

    return results


def main() -> None:
    """CLI entrypoint to train classical baselines and save metrics."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ensure_directories()

    train_df = pd.read_csv(PROCESSED_DATA_DIR / "isot_train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "isot_val.csv")
    test_path = PROCESSED_DATA_DIR / "isot_test.csv"
    liar_path = PROCESSED_DATA_DIR / "liar_eval.csv"

    test_df = pd.read_csv(test_path) if test_path.exists() else None
    liar_df = pd.read_csv(liar_path) if liar_path.exists() else None

    results = train_and_evaluate_baselines(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        liar_df=liar_df,
    )

    out_path = REPORTS_DIR / "baseline_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved baseline metrics to %s", out_path)


if __name__ == "__main__":
    main()
