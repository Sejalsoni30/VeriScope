"""Evaluation, calibration, confusion matrices, and cross-dataset analysis (Step 6).

Produces reproducible metrics and plots under ``reports/`` and ``reports/figures/``
to answer RQ1 (Transformers vs classical ML) and RQ2 (ISOT -> LIAR drop).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from veriscope.config import REPORTS_DIR, ensure_directories
from veriscope.data import ID2LABEL

logger = logging.getLogger(__name__)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) for binary probabilities."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(y_true[mask]))
        bin_conf = float(np.mean(y_prob[mask]))
        ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_full_metrics(
    y_true: np.ndarray,
    y_prob_fake: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification and probability-calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob_fake = np.clip(np.asarray(y_prob_fake, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_fake >= threshold).astype(int)

    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_fake": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_fake": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob_fake)),
        "ece": compute_ece(y_true, y_prob_fake, n_bins=10),
    }
    metrics["roc_auc"] = (
        float(roc_auc_score(y_true, y_prob_fake)) if len(np.unique(y_true)) == 2 else float("nan")
    )
    return {k: round(v, 4) for k, v in metrics.items()}


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Find scalar temperature T > 0 minimizing binary cross-entropy via grid search."""
    logits = np.asarray(logits, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    best_t = 1.0
    best_nll = float("inf")

    for t in np.linspace(0.25, 5.0, 96):
        scaled = np.clip(logits / t, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-scaled))
        eps = 1e-7
        probs = np.clip(probs, eps, 1.0 - eps)
        nll = -float(np.mean(y_true * np.log(probs) + (1.0 - y_true) * np.log(1.0 - probs)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
) -> Path:
    """Render and save a clean binary confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = [ID2LABEL[0], ID2LABEL[1]]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=11)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_calibration_curve(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "Reliability Diagram (Calibration Curve)",
) -> Path:
    """Plot reliability curves for one or more models."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")

    for name, (y_true, y_prob) in curves.items():
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
        ece = compute_ece(y_true, y_prob)
        ax.plot(mean_pred, frac_pos, marker="o", label=f"{name} (ECE={ece:.3f})")

    ax.set_xlabel("Mean predicted P(FAKE)")
    ax.set_ylabel("Fraction actually FAKE")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_comparison_table(
    model_results: list[dict[str, Any]],
    out_csv: Path | None = None,
    out_md: Path | None = None,
) -> pd.DataFrame:
    """Build comparison table across models with ISOT -> LIAR drop delta (RQ1 & RQ2)."""
    rows = []
    for entry in model_results:
        isot = entry.get("isot_test", {})
        liar = entry.get("liar_cross", {})
        isot_f1 = isot.get("f1_macro")
        liar_f1 = liar.get("f1_macro")
        drop = (
            round(float(isot_f1 - liar_f1), 4)
            if isinstance(isot_f1, (int, float)) and isinstance(liar_f1, (int, float))
            else None
        )
        rows.append(
            {
                "model": entry.get("model", "unknown"),
                "isot_acc": isot.get("accuracy"),
                "isot_f1_macro": isot_f1,
                "isot_roc_auc": isot.get("roc_auc"),
                "isot_ece": isot.get("ece"),
                "liar_acc": liar.get("accuracy"),
                "liar_f1_macro": liar_f1,
                "liar_roc_auc": liar.get("roc_auc"),
                "f1_drop_isot_to_liar": drop,
            }
        )

    df = pd.DataFrame(rows)
    if out_csv:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(df.to_markdown(index=False) + "\n", encoding="utf-8")
    return df


def compile_reports(reports_dir: Path | None = None) -> pd.DataFrame:
    """Merge saved Step 3–5 JSON reports into a unified comparison table."""
    ensure_directories()
    r_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    entries: list[dict[str, Any]] = []

    baseline_path = r_dir / "baseline_results.json"
    if baseline_path.exists():
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
        for model_name, metrics in data.get("models", {}).items():
            entries.append({"model": f"tfidf_{model_name}", **metrics})

    for fname, label in (
        ("bilstm_results.json", "bilstm_glove"),
        ("distilbert_results.json", "distilbert_en"),
        ("xlmr_results.json", "xlmr_hinglish"),
    ):
        fpath = r_dir / fname
        if fpath.exists():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            entries.append({"model": label, **data})

    return build_comparison_table(
        entries,
        out_csv=r_dir / "model_comparison.csv",
        out_md=r_dir / "model_comparison.md",
    )


def main() -> None:
    """CLI entrypoint to compile saved model reports."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = compile_reports()
    logger.info(
        "Compiled comparison table (%d models) to %s",
        len(df),
        REPORTS_DIR / "model_comparison.md",
    )
    if not df.empty:
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
