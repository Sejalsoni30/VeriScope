"""Unit tests for Step 1 leakage removal, deduplication, and stratified splits.

Runs completely offline without requiring Kaggle datasets to be downloaded.
"""

from __future__ import annotations

import pandas as pd

from veriscope.cleaning import clean_text, count_leakage_hits, remove_leakage
from veriscope.data import deduplicate_dataframe, load_liar, stratified_split


def test_remove_leakage_strips_reuters_dateline_date_and_url() -> None:
    raw = (
        "WASHINGTON (Reuters) - The Senate passed a bill on January 15, 2017. "
        "More details at https://example.com/news/123 and pic.twitter.com/abcXYZ. "
        "Contact tips@example.org. Featured image via Getty Images."
    )
    cleaned = remove_leakage(raw)

    assert "reuters" not in cleaned.lower()
    assert "washington" not in cleaned.lower()
    assert "january 15, 2017" not in cleaned.lower()
    assert "https://" not in cleaned.lower()
    assert "pic.twitter.com" not in cleaned.lower()
    assert "tips@example.org" not in cleaned.lower()
    assert "getty images" not in cleaned.lower()
    assert "The Senate passed a bill" in cleaned


def test_clean_text_toggle_for_ablation() -> None:
    raw = "LONDON (Reuters) - Markets rose on 2024-05-01."
    with_removal = clean_text(raw, remove_leakage_signals=True)
    without_removal = clean_text(raw, remove_leakage_signals=False)

    assert "reuters" not in with_removal.lower()
    assert "reuters" in without_removal.lower()


def test_count_leakage_hits() -> None:
    texts = [
        "WASHINGTON (Reuters) - Policy update.",
        "Read more at https://fakeblog.example/post",
        "Normal sentence with no artifact here.",
    ]
    hits = count_leakage_hits(texts)
    assert hits["dateline_agency"] == 1
    assert hits["agency_tag"] == 1
    assert hits["url"] == 1


def test_deduplicate_removes_exact_and_conflicting_rows() -> None:
    df = pd.DataFrame(
        {
            "text_clean": [
                "Breaking economic policy shifts markets sharply today.",
                "Breaking economic policy shifts markets sharply today!",  # punctuation dup
                "Ambiguous viral story repeated with conflicting labels here.",
                "Ambiguous viral story repeated with conflicting labels here.",
                "Too short",
                "Another clean unique news report about public health policy.",
            ],
            "label": [0, 0, 0, 1, 1, 1],
        }
    )

    dedup_df, stats = deduplicate_dataframe(df, min_chars=20)

    assert stats["rows_dropped_short"] == 1
    assert stats["rows_dropped_conflicting"] == 2
    assert stats["rows_dropped_duplicates"] == 1
    assert stats["rows_final"] == 2
    assert set(dedup_df["label"].tolist()) == {0, 1}


def test_stratified_split_zero_overlap_and_balanced() -> None:
    rows = []
    for i in range(100):
        label = i % 2
        rows.append(
            {
                "text_clean": f"Unique sample news article number {i} for label {label}.",
                "label": label,
            }
        )
    df = pd.DataFrame(rows)
    dedup_df, _ = deduplicate_dataframe(df, min_chars=10)

    train_df, val_df, test_df = stratified_split(
        dedup_df, label_col="label", val_size=0.15, test_size=0.15, seed=42
    )

    assert len(train_df) == 70
    assert len(val_df) == 15
    assert len(test_df) == 15

    # Ensure disjoint sets
    assert set(train_df["dedup_key"]).isdisjoint(set(val_df["dedup_key"]))
    assert set(train_df["dedup_key"]).isdisjoint(set(test_df["dedup_key"]))
    assert set(val_df["dedup_key"]).isdisjoint(set(test_df["dedup_key"]))

    # Stratified balance (~50% FAKE in each split)
    for part in (train_df, val_df, test_df):
        assert 0.40 <= part["label"].mean() <= 0.60


def test_load_liar_binary_mapping_drops_half_true(tmp_path) -> None:
    tsv_lines = [
        (
            "1\ttrue\tConfirmed statement about budget numbers."
            "\tsub\tspk\tjob\tCA\tdem\t1\t0\t0\t0\t0\tctx"
        ),
        (
            "2\thalf-true\tPartially true claim that mixes facts."
            "\tsub\tspk\tjob\tTX\trep\t0\t0\t1\t0\t0\tctx"
        ),
        (
            "3\tpants-fire\tWait skip unknown label."
            "\tsub\tspk\tjob\tNY\tdem\t0\t0\t0\t0\t0\tctx"
        ),
        (
            "4\tpants-on-fire\tCompletely fabricated claim about taxes."
            "\tsub\tspk\tjob\tFL\trep\t0\t1\t0\t0\t1\tctx"
        ),
    ]
    (tmp_path / "test.tsv").write_text("\n".join(tsv_lines), encoding="utf-8")

    df = load_liar(raw_dir=tmp_path, include_half_true=False)
    assert len(df) == 2
    assert df["label"].tolist() == [0, 1]
