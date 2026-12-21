"""Exploratory Data Analysis (EDA) and leakage audit plots for VeriScope (Step 2).

Generates publication-ready figures under ``reports/figures/`` and a concise
Markdown summary under ``reports/eda_notes.md`` without modifying splits.

Run after Step 1:
    python -m veriscope.eda
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

try:
    import seaborn as sns

    sns.set_theme(style="whitegrid")
except ImportError:
    plt.style.use("ggplot")

from veriscope.cleaning import count_leakage_hits
from veriscope.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, ensure_directories
from veriscope.data import ID2LABEL

logger = logging.getLogger(__name__)


def plot_class_distribution(
    train_df: pd.DataFrame,
    liar_df: pd.DataFrame | None,
    out_dir: Path,
) -> Path:
    """Plot class balance for ISOT train and (optionally) LIAR eval."""
    n_cols = 2 if liar_df is not None else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.5 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]

    isot_counts = train_df["label"].map(ID2LABEL).value_counts().reindex(["REAL", "FAKE"], fill_value=0)
    axes[0].bar(isot_counts.index, isot_counts.values, color=["#2b8a3e", "#c92a2a"])
    axes[0].set_title("ISOT Train Class Distribution")
    axes[0].set_ylabel("Articles")
    for idx, val in enumerate(isot_counts.values):
        axes[0].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    if liar_df is not None:
        liar_counts = (
            liar_df["label"].map(ID2LABEL).value_counts().reindex(["REAL", "FAKE"], fill_value=0)
        )
        axes[1].bar(liar_counts.index, liar_counts.values, color=["#2b8a3e", "#c92a2a"])
        axes[1].set_title("LIAR Binary Class Distribution (RQ2)")
        axes[1].set_ylabel("Statements")
        for idx, val in enumerate(liar_counts.values):
            axes[1].text(idx, val, f"{val:,}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path = out_dir / "class_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_length_distribution(train_df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot word-count distributions for REAL vs FAKE articles."""
    word_counts = train_df["text_clean"].fillna("").str.split().str.len()
    cap = int(np.percentile(word_counts, 99)) if len(word_counts) else 1000

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for lbl, color in ((0, "#2b8a3e"), (1, "#c92a2a")):
        subset = word_counts[train_df["label"] == lbl].clip(upper=cap)
        ax.hist(subset, bins=40, alpha=0.55, label=ID2LABEL[lbl], color=color, density=True)
    ax.set_title("ISOT Article Word Count Distribution (Capped at 99th Percentile)")
    ax.set_xlabel("Words (cleaned text)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "word_length_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_subject_leakage(train_df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Visualize ISOT subject vs label to expose near-perfect target leakage."""
    if "subject" not in train_df.columns:
        return None

    ctab = pd.crosstab(train_df["subject"], train_df["label"].map(ID2LABEL))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ctab.plot(kind="barh", stacked=True, color=["#2b8a3e", "#c92a2a"], ax=ax)
    ax.set_title("ISOT Subject vs. Label (Leakage Warning!)")
    ax.set_xlabel("Articles")
    ax.set_ylabel("Subject")
    fig.tight_layout()
    out_path = out_dir / "isot_subject_leakage.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_leakage_before_after(train_df: pd.DataFrame, out_dir: Path) -> Path | None:
    """Compare leakage regex hit counts before vs after cleaning."""
    if "text_no_leak_removal" not in train_df.columns:
        return None

    before = count_leakage_hits(train_df["text_no_leak_removal"])
    after = count_leakage_hits(train_df["text_clean"])
    keys = list(before.keys())
    x = np.arange(len(keys))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - width / 2, [before[k] for k in keys], width, label="Before cleaning", color="#d9480f")
    ax.bar(x + width / 2, [after[k] for k in keys], width, label="After cleaning", color="#1971c2")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=25, ha="right")
    ax.set_ylabel("Matching documents (train split)")
    ax.set_title("Leakage Artifact Hits: Before vs. After Removal (RQ3)")
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "leakage_before_after.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_top_ngrams(
    train_df: pd.DataFrame,
    out_dir: Path,
    top_k: int = 15,
    ngram_range: tuple[int, int] = (1, 2),
) -> Path:
    """Plot most frequent n-grams in REAL vs FAKE cleaned training articles."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (lbl, color) in zip(axes, ((0, "#2b8a3e"), (1, "#c92a2a"))):
        texts = train_df.loc[train_df["label"] == lbl, "text_clean"].fillna("")
        vec = CountVectorizer(stop_words="english", max_features=3000, ngram_range=ngram_range)
        matrix = vec.fit_transform(texts)
        freqs = np.asarray(matrix.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        top_idx = np.argsort(freqs)[-top_k:]

        ax.barh(terms[top_idx], freqs[top_idx], color=color, alpha=0.85)
        ax.set_title(f"Top {top_k} N-grams — {ID2LABEL[lbl]} (ISOT Train)")
        ax.set_xlabel("Frequency")

    fig.tight_layout()
    out_path = out_dir / "top_ngrams.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_eda(
    processed_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, object]:
    """Generate all Step 2 EDA plots and Markdown leakage notes."""
    ensure_directories()
    p_dir = Path(processed_dir) if processed_dir else PROCESSED_DATA_DIR
    f_dir = Path(figures_dir) if figures_dir else FIGURES_DIR
    r_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    f_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(p_dir / "isot_train.csv")
    liar_path = p_dir / "liar_eval.csv"
    liar_df = pd.read_csv(liar_path) if liar_path.exists() else None

    saved: list[str] = []
    for path in (
        plot_class_distribution(train_df, liar_df, f_dir),
        plot_length_distribution(train_df, f_dir),
        plot_subject_leakage(train_df, f_dir),
        plot_leakage_before_after(train_df, f_dir),
        plot_top_ngrams(train_df, f_dir),
    ):
        if path is not None:
            saved.append(str(path.name))

    notes_lines = [
        "# VeriScope EDA & Leakage Audit Notes",
        "",
        "Generated automatically from `isot_train.csv` (train split only — test set never inspected!).",
        "",
        f"- **ISOT train rows:** {len(train_df):,}",
        f"- **REAL count:** {int((train_df['label'] == 0).sum()):,}",
        f"- **FAKE count:** {int((train_df['label'] == 1).sum()):,}",
        f"- **Median cleaned words (REAL):** "
        f"{int(train_df.loc[train_df['label'] == 0, 'text_clean'].fillna('').str.split().str.len().median())}",
        f"- **Median cleaned words (FAKE):** "
        f"{int(train_df.loc[train_df['label'] == 1, 'text_clean'].fillna('').str.split().str.len().median())}",
        "",
        "## Figures Saved",
        *[f"- `reports/figures/{name}`" for name in saved],
        "",
        "## Key Leakage Findings to Discuss (RQ3)",
        "1. **Subject column shortcut:** Check `isot_subject_leakage.png` — subjects do not overlap across classes in ISOT.",
        "2. **Publisher/dateline watermarks:** Check `leakage_before_after.png` — Reuters tags, dates, URLs, and image credits are heavily class-skewed.",
        "3. **Length bias:** Compare median lengths — long formal wire articles vs. short blog posts can leak style rather than veracity.",
        "4. **Domain shift (ISOT → LIAR):** LIAR consists of short political statements rather than full news articles.",
    ]
    notes_path = r_dir / "eda_notes.md"
    notes_path.write_text("\n".join(notes_lines) + "\n", encoding="utf-8")

    summary = {"train_rows": len(train_df), "figures_saved": saved, "notes_path": str(notes_path)}
    (r_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for Step 2 EDA."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    summary = run_eda()
    logger.info("EDA complete: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
