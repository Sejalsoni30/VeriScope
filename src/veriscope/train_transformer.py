"""Reusable Transformer fine-tuning trainer for DistilBERT (Step 5) & XLM-R (Step 9).

Features:
    - Mixed precision (fp16) automatically enabled on CUDA (Colab T4 GPU).
    - Early stopping on validation macro F1.
    - Checkpointing (best model restored automatically).
    - Optional upload to Hugging Face Hub via HF_TOKEN env var (NEVER commit weights to Git!).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from veriscope.config import MAX_SEQ_LENGTH, MODELS_DIR, SEED, seed_everything
from veriscope.data import ID2LABEL, LABEL2ID

logger = logging.getLogger(__name__)


@dataclass
class TransformerTrainConfig:
    """Configuration for Transformer sequence-classification fine-tuning."""

    model_name: str = "distilbert-base-uncased"
    output_dir: str = str(MODELS_DIR / "distilbert_en")
    max_length: int = MAX_SEQ_LENGTH
    batch_size: int = 16
    eval_batch_size: int = 32
    epochs: int = 3
    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 2
    seed: int = SEED
    push_to_hub_repo: str | None = None


def _compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    """Compute Hugging Face Trainer evaluation metrics."""
    logits, labels = eval_pred
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
    probs_fake = probs[:, 1]
    preds = np.argmax(probs, axis=-1)

    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision_fake": float(precision_score(labels, preds, zero_division=0)),
        "recall_fake": float(recall_score(labels, preds, zero_division=0)),
        "f1_fake": float(f1_score(labels, preds, zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }
    if len(np.unique(labels)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(labels, probs_fake))
    return metrics


def _to_hf_dataset(
    df: pd.DataFrame,
    tokenizer: Any,
    text_col: str,
    max_length: int,
) -> Dataset:
    """Convert pandas DataFrame into a tokenized Hugging Face Dataset."""
    ds = Dataset.from_dict(
        {
            "text": df[text_col].fillna("").astype(str).tolist(),
            "label": df["label"].astype(int).tolist(),
        }
    )

    def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    return ds.map(_tokenize, batched=True, remove_columns=["text"])


def push_model_to_hub(local_model_dir: Path, repo_id: str, token: str | None = None) -> None:
    """Upload trained model weights & tokenizer to Hugging Face Hub (never GitHub)."""
    hf_token = token or os.getenv("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError(
            "HF_TOKEN is not set. Store your Hugging Face write token in .env or "
            "Colab Secrets (never commit it!)."
        )

    tokenizer = AutoTokenizer.from_pretrained(local_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(local_model_dir)
    tokenizer.push_to_hub(repo_id, token=hf_token)
    model.push_to_hub(repo_id, token=hf_token)
    logger.info("Successfully uploaded %s to Hugging Face Hub repo %s", local_model_dir, repo_id)


def train_transformer(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: TransformerTrainConfig,
    test_df: pd.DataFrame | None = None,
    liar_df: pd.DataFrame | None = None,
    text_col: str = "text_clean",
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune a sequence classifier with early stopping, fp16, and checkpointing."""
    seed_everything(cfg.seed)
    use_fp16 = torch.cuda.is_available()

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = _to_hf_dataset(train_df, tokenizer, text_col=text_col, max_length=cfg.max_length)
    val_ds = _to_hf_dataset(val_df, tokenizer, text_col=text_col, max_length=cfg.max_length)

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.epochs,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        fp16=use_fp16,
        seed=cfg.seed,
        data_seed=cfg.seed,
        save_total_limit=2,
        report_to="none",
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )

    trainer.train()

    best_dir = Path(cfg.output_dir) / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    results: dict[str, Any] = {
        "model_name": cfg.model_name,
        "fp16": use_fp16,
        "seed": cfg.seed,
        "best_model_dir": str(best_dir),
        "val": {
            k: round(float(v), 4)
            for k, v in trainer.evaluate(val_ds).items()
            if isinstance(v, (int, float))
        },
    }

    if test_df is not None:
        test_ds = _to_hf_dataset(test_df, tokenizer, text_col=text_col, max_length=cfg.max_length)
        results["isot_test"] = {
            k: round(float(v), 4)
            for k, v in trainer.evaluate(test_ds).items()
            if isinstance(v, (int, float))
        }

    if liar_df is not None:
        liar_ds = _to_hf_dataset(
            liar_df, tokenizer, text_col="text_clean", max_length=cfg.max_length
        )
        results["liar_cross"] = {
            k: round(float(v), 4)
            for k, v in trainer.evaluate(liar_ds).items()
            if isinstance(v, (int, float))
        }

    if cfg.push_to_hub_repo:
        push_model_to_hub(best_dir, cfg.push_to_hub_repo)

    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results
