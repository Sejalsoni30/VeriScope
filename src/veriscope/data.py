"""Dataset loading, deduplication, and leak-free splitting for VeriScope.

Label convention (used consistently across ALL experiments and APIs):
    0 -> REAL
    1 -> FAKE

Supported datasets:
    - ISOT Fake News Dataset (True.csv, Fake.csv) -> primary train/val/test
    - LIAR Benchmark (train.tsv, valid.tsv, test.tsv) -> cross-dataset test

Run directly from CLI once raw files are placed in ``data/raw/``:
    python -m veriscope.data
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from veriscope.cleaning import clean_text, count_leakage_hits, make_dedup_key
from veriscope.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SEED,
    ensure_directories,
)

logger = logging.getLogger(__name__)

# Consistent project-wide label mapping (positive class = FAKE to flag)
LABEL2ID: dict[str, int] = {"REAL": 0, "FAKE": 1}
ID2LABEL: dict[int, str] = {0: "REAL", 1: "FAKE"}

# Official LIAR TSV column schema (Wang, 2017) — files have no header row
LIAR_COLUMNS: list[str] = [
    "id",
    "label_6way",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state",
    "party",
    "bare_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

# Binary mapping for LIAR cross-dataset evaluation
LIAR_REAL_LABELS: set[str] = {"true", "mostly-true"}
LIAR_FAKE_LABELS: set[str] = {"false", "barely-true", "pants-on-fire"}


def _combine_title_body(title: str, body: str) -> str:
    """Safely combine headline and body text."""
    t = title.strip() if isinstance(title, str) else ""
    b = body.strip() if isinstance(body, str) else ""
    if t and b:
        return f"{t}. {b}"
    return t or b


def _locate_file(directory: Path, candidates: list[str]) -> Path:
    """Find the first matching filename (handles nested Kaggle folders too)."""
    for name in candidates:
        direct = directory / name
        if direct.exists():
            return direct
    for name in candidates:
        matches = list(directory.rglob(name))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find any of {candidates} under {directory}. "
        "Please download the dataset and place it in data/raw/."
    )


def load_isot(raw_dir: Path | None = None) -> pd.DataFrame:
    """Load the ISOT Fake News Dataset (True.csv & Fake.csv).

    WARNING: In ISOT, the ``subject`` column is almost perfectly correlated
    with the label and must NOT be fed blindly as an input feature.
    """
    base_dir = Path(raw_dir) if raw_dir else RAW_DATA_DIR
    true_path = _locate_file(base_dir, ["True.csv", "true.csv"])
    fake_path = _locate_file(base_dir, ["Fake.csv", "fake.csv"])

    df_true = pd.read_csv(true_path)
    df_fake = pd.read_csv(fake_path)

    df_true["label"] = LABEL2ID["REAL"]
    df_fake["label"] = LABEL2ID["FAKE"]

    df = pd.concat([df_true, df_fake], ignore_index=True)

    # Normalize expected columns cleanly
    for col in ("title", "text", "subject", "date"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    df["raw_text"] = [
        _combine_title_body(t, b) for t, b in zip(df["title"], df["text"])
    ]
    df["source_dataset"] = "isot"
    df = df.rename(columns={"date": "raw_date"})

    return df[["title", "text", "raw_text", "subject", "raw_date", "label", "source_dataset"]]


def load_liar(
    raw_dir: Path | None = None,
    include_half_true: bool = False,
) -> pd.DataFrame:
    """Load the LIAR dataset for cross-dataset generalization testing (RQ2).

    By default, ``half-true`` statements are dropped because they do not map
    cleanly to binary REAL/FAKE labels.

    WARNING: Speaker credit-history columns (*_counts) are preserved for RQ4
    analysis only — do NOT mix them into text-only model comparisons.
    """
    base_dir = Path(raw_dir) if raw_dir else RAW_DATA_DIR
    splits: list[pd.DataFrame] = []

    for split_name in ("train", "valid", "test"):
        try:
            path = _locate_file(base_dir, [f"{split_name}.tsv"])
        except FileNotFoundError:
            logger.warning("LIAR split %s.tsv not found in %s; skipping.", split_name, base_dir)
            continue
        part = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=LIAR_COLUMNS,
            quoting=3,  # QUOTE_NONE avoids broken rows from stray quotes in TSV
            on_bad_lines="warn",
        )
        part["original_split"] = split_name
        splits.append(part)

    if not splits:
        raise FileNotFoundError(
            f"No LIAR TSV files (train.tsv, valid.tsv, test.tsv) found under {base_dir}."
        )

    df = pd.concat(splits, ignore_index=True)
    df["label_6way"] = df["label_6way"].astype(str).str.strip().str.lower()
    df["statement"] = df["statement"].fillna("").astype(str)

    def _map_label(raw_label: str) -> int | None:
        if raw_label in LIAR_REAL_LABELS:
            return LABEL2ID["REAL"]
        if raw_label in LIAR_FAKE_LABELS:
            return LABEL2ID["FAKE"]
        if raw_label == "half-true" and include_half_true:
            return LABEL2ID["REAL"]
        return None

    df["label"] = df["label_6way"].map(_map_label)
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    df["raw_text"] = df["statement"]
    df["text_clean"] = df["raw_text"].map(lambda s: clean_text(s, remove_leakage_signals=True))
    df["source_dataset"] = "liar"
    return df


def deduplicate_dataframe(
    df: pd.DataFrame,
    text_col: str = "text_clean",
    label_col: str = "label",
    min_chars: int = 30,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop empty/short rows, conflicting-label duplicates, and exact duplicates.

    Must be called BEFORE train/val/test splitting to prevent train-test leakage.
    """
    stats: dict[str, int] = {"rows_initial": int(len(df))}

    work = df.copy()
    work["text_len_clean"] = work[text_col].astype(str).str.len()
    work = work[work["text_len_clean"] >= min_chars].copy()
    stats["rows_dropped_short"] = stats["rows_initial"] - int(len(work))

    work["dedup_key"] = work[text_col].map(make_dedup_key)
    work = work[work["dedup_key"].str.len() > 0].copy()

    # Drop any text that appears with conflicting labels (ambiguous / noisy)
    label_counts = work.groupby("dedup_key")[label_col].nunique()
    conflicting_keys = set(label_counts[label_counts > 1].index)
    if conflicting_keys:
        before = len(work)
        work = work[~work["dedup_key"].isin(conflicting_keys)].copy()
        stats["rows_dropped_conflicting"] = int(before - len(work))
    else:
        stats["rows_dropped_conflicting"] = 0

    before_dedup = len(work)
    work = work.drop_duplicates(subset=["dedup_key"], keep="first").copy()
    stats["rows_dropped_duplicates"] = int(before_dedup - len(work))
    stats["rows_final"] = int(len(work))

    return work.reset_index(drop=True), stats


def stratified_split(
    df: pd.DataFrame,
    label_col: str = "label",
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified 70/15/15 split BEFORE any vectorization or fitting."""
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError("val_size and test_size must be in (0, 1) and sum to < 1.")

    temp_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_size,
        stratify=df[label_col],
        random_state=seed,
    )

    rel_test_size = test_size / temp_size
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_size,
        stratify=temp_df[label_col],
        random_state=seed,
    )

    # Safety check: guarantee zero duplicate leakage across splits
    if "dedup_key" in df.columns:
        k_train = set(train_df["dedup_key"])
        k_val = set(val_df["dedup_key"])
        k_test = set(test_df["dedup_key"])
        assert k_train.isdisjoint(k_val), "Leakage detected between train and val!"
        assert k_train.isdisjoint(k_test), "Leakage detected between train and test!"
        assert k_val.isdisjoint(k_test), "Leakage detected between val and test!"

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def prepare_isot_splits(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    seed: int = SEED,
    min_chars: int = 30,
    val_size: float = 0.15,
    test_size: float = 0.15,
    save_outputs: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Run full ISOT pipeline: load -> clean -> audit -> dedup -> stratified split."""
    df = load_isot(raw_dir=raw_dir)

    # Keep BOTH raw (HTML-only cleaned) and leakage-removed text for Step 8 ablation
    df["text_no_leak_removal"] = df["raw_text"].map(
        lambda s: clean_text(s, remove_leakage_signals=False)
    )
    df["text_clean"] = df["raw_text"].map(
        lambda s: clean_text(s, remove_leakage_signals=True)
    )

    # Simple non-leaking text metadata for RQ4
    df["title_char_len"] = df["title"].str.len()
    df["raw_word_count"] = df["raw_text"].str.split().str.len()
    df["clean_word_count"] = df["text_clean"].str.split().str.len()

    # Audit leakage counts BEFORE vs AFTER cleaning
    leakage_before = count_leakage_hits(df["text_no_leak_removal"])
    leakage_after = count_leakage_hits(df["text_clean"])

    # Deduplicate on leakage-removed text BEFORE splitting
    dedup_df, dedup_stats = deduplicate_dataframe(
        df, text_col="text_clean", label_col="label", min_chars=min_chars
    )

    train_df, val_df, test_df = stratified_split(
        dedup_df, label_col="label", val_size=val_size, test_size=test_size, seed=seed
    )

    splits = {"train": train_df, "val": val_df, "test": test_df}

    summary: dict[str, Any] = {
        "seed": seed,
        "dataset": "isot",
        "dedup_stats": dedup_stats,
        "leakage_hits_before": leakage_before,
        "leakage_hits_after": leakage_after,
        "splits": {
            name: {
                "rows": int(len(part)),
                "real_count": int((part["label"] == LABEL2ID["REAL"]).sum()),
                "fake_count": int((part["label"] == LABEL2ID["FAKE"]).sum()),
                "fake_ratio": round(float((part["label"] == LABEL2ID["FAKE"]).mean()), 4),
            }
            for name, part in splits.items()
        },
        "unique_subjects_by_label": {
            ID2LABEL[lbl]: sorted(
                dedup_df.loc[dedup_df["label"] == lbl, "subject"].unique().tolist()
            )
            for lbl in (0, 1)
        },
    }

    if save_outputs:
        ensure_directories()
        out_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, part in splits.items():
            part.to_csv(out_dir / f"isot_{name}.csv", index=False)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with (REPORTS_DIR / "data_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return splits, summary


def prepare_liar_eval(
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    include_half_true: bool = False,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, clean, and deduplicate LIAR for cross-dataset evaluation (RQ2)."""
    df = load_liar(raw_dir=raw_dir, include_half_true=include_half_true)
    dedup_df, dedup_stats = deduplicate_dataframe(
        df, text_col="text_clean", label_col="label", min_chars=15
    )

    summary: dict[str, Any] = {
        "dataset": "liar",
        "include_half_true": include_half_true,
        "dedup_stats": dedup_stats,
        "real_count": int((dedup_df["label"] == LABEL2ID["REAL"]).sum()),
        "fake_count": int((dedup_df["label"] == LABEL2ID["FAKE"]).sum()),
        "fake_ratio": round(float((dedup_df["label"] == LABEL2ID["FAKE"]).mean()), 4),
    }

    if save_outputs:
        ensure_directories()
        out_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        dedup_df.to_csv(out_dir / "liar_eval.csv", index=False)

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with (REPORTS_DIR / "liar_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return dedup_df, summary


def main() -> None:
    """CLI entrypoint to prepare ISOT (and LIAR if present) datasets."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ensure_directories()

    logger.info("Preparing ISOT dataset from %s ...", RAW_DATA_DIR)
    _, isot_summary = prepare_isot_splits()
    logger.info("ISOT summary:\n%s", json.dumps(isot_summary, indent=2))

    try:
        logger.info("Checking for LIAR dataset in %s ...", RAW_DATA_DIR)
        _, liar_summary = prepare_liar_eval()
        logger.info("LIAR summary:\n%s", json.dumps(liar_summary, indent=2))
    except FileNotFoundError as exc:
        logger.warning("Skipping LIAR for now: %s", exc)


if __name__ == "__main__":
    main()
