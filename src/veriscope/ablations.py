"""Controlled ablation experiments for RQ3 & RQ4 (Step 8).

Compares Logistic Regression TF-IDF across:
    1. Leakage removal ON vs OFF (`text_clean` vs `text_no_leak_removal`)
    2. Safe length metadata ON vs OFF (`title_char_len`, `clean_word_count`)
    3. Diagnostic ONLY: adding ISOT `subject` to quantify how severely it leaks!

Run after Step 1:
    python -m veriscope.ablations
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression

from veriscope.baselines import build_pipeline, evaluate_binary_predictions
from veriscope.config import PROCESSED_DATA_DIR, REPORTS_DIR, SEED, ensure_directories

logger = logging.getLogger(__name__)


def run_single_ablation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    name: str,
    text_col: str,
    metadata_num_cols: list[str] | None = None,
    metadata_cat_cols: list[str] | None = None,
    liar_df: pd.DataFrame | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """Train one controlled Logistic Regression configuration and evaluate."""
    feature_cols = [text_col] + (metadata_num_cols or []) + (metadata_cat_cols or [])
    pipe = build_pipeline(
        estimator=LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        text_col=text_col,
        max_features=20000,
        metadata_num_cols=metadata_num_cols,
        metadata_cat_cols=metadata_cat_cols,
    )
    pipe.fit(train_df[feature_cols], train_df["label"].to_numpy())

    test_probs = pipe.predict_proba(test_df[feature_cols])[:, 1]
    result: dict[str, Any] = {
        "experiment": name,
        "text_col": text_col,
        "metadata_num_cols": metadata_num_cols or [],
        "metadata_cat_cols": metadata_cat_cols or [],
        "isot_test": evaluate_binary_predictions(test_df["label"].to_numpy(), test_probs),
    }

    if liar_df is not None and not metadata_cat_cols:
        liar_in = pd.DataFrame({text_col: liar_df["text_clean"].fillna("")})
        for col in metadata_num_cols or []:
            if col == "title_char_len":
                liar_in[col] = 0
            else:
                liar_in[col] = liar_df["text_clean"].fillna("").str.split().str.len()
        liar_probs = pipe.predict_proba(liar_in)[:, 1]
        result["liar_cross"] = evaluate_binary_predictions(liar_df["label"].to_numpy(), liar_probs)

    return result


def run_ablation_suite(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    liar_df: pd.DataFrame | None = None,
    seed: int = SEED,
    reports_dir: Path | None = None,
) -> pd.DataFrame:
    """Run all Step 8 ablations and save JSON + Markdown tables."""
    configs = [
        ("clean_text_only", "text_clean", None, None),
        ("no_leakage_removal_text_only", "text_no_leak_removal", None, None),
        (
            "clean_text_plus_safe_length_meta",
            "text_clean",
            ["title_char_len", "clean_word_count"],
            None,
        ),
        ("DIAGNOSTIC_clean_text_plus_leaky_subject", "text_clean", None, ["subject"]),
    ]

    records = []
    for name, text_col, num_cols, cat_cols in configs:
        if text_col not in train_df.columns:
            logger.warning("Skipping %s because column %s is missing.", name, text_col)
            continue
        if num_cols and not all(c in train_df.columns for c in num_cols):
            continue
        if cat_cols and not all(c in train_df.columns for c in cat_cols):
            continue
        records.append(
            run_single_ablation(
                train_df=train_df,
                test_df=test_df,
                name=name,
                text_col=text_col,
                metadata_num_cols=num_cols,
                metadata_cat_cols=cat_cols,
                liar_df=liar_df,
                seed=seed,
            )
        )

    rows = [
        {
            "experiment": r["experiment"],
            "isot_f1_macro": r["isot_test"]["f1_macro"],
            "isot_roc_auc": r["isot_test"]["roc_auc"],
            "liar_f1_macro": r.get("liar_cross", {}).get("f1_macro"),
            "liar_roc_auc": r.get("liar_cross", {}).get("roc_auc"),
        }
        for r in records
    ]
    df_out = pd.DataFrame(rows)

    if reports_dir is not None:
        r_dir = Path(reports_dir)
        r_dir.mkdir(parents=True, exist_ok=True)
        (r_dir / "ablation_results.json").write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        (r_dir / "ablation_results.md").write_text(
            df_out.to_markdown(index=False) + "\n", encoding="utf-8"
        )

    return df_out


def main() -> None:
    """CLI entrypoint for Step 8 ablations."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ensure_directories()
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "isot_train.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "isot_test.csv")
    liar_path = PROCESSED_DATA_DIR / "liar_eval.csv"
    liar_df = pd.read_csv(liar_path) if liar_path.exists() else None

    df_out = run_ablation_suite(train_df, test_df, liar_df=liar_df, reports_dir=REPORTS_DIR)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()
