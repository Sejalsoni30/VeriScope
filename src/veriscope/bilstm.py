"""BiLSTM baseline with optional GloVe pretrained embeddings (Step 4).

Designed for Google Colab (free T4 GPU) or CPU fallback on small subsets.
Builds vocabulary strictly on the training split to prevent data leakage.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from veriscope.baselines import evaluate_binary_predictions
from veriscope.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR, SEED, seed_everything

logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def simple_tokenize(text: str) -> list[str]:
    """Lowercase regex tokenizer compatible with GloVe vocabularies."""
    if not isinstance(text, str):
        return []
    return TOKEN_RE.findall(text.lower())


def build_vocab(
    texts: Iterable[str],
    max_vocab_size: int = 30000,
    min_freq: int = 2,
) -> dict[str, int]:
    """Build word-to-index vocabulary strictly from training texts."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(simple_tokenize(text))

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, freq in counter.most_common(max_vocab_size - 2):
        if freq < min_freq:
            break
        vocab[word] = len(vocab)
    return vocab


def load_glove_embeddings(
    vocab: dict[str, int],
    glove_path: Path | None,
    embedding_dim: int = 100,
    seed: int = SEED,
) -> tuple[np.ndarray, int]:
    """Initialize embedding matrix from GloVe text file (or random normal fallback)."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=0.0, scale=0.1, size=(len(vocab), embedding_dim)).astype(np.float32)
    matrix[vocab[PAD_TOKEN]] = 0.0

    if glove_path is None or not Path(glove_path).exists():
        logger.warning("GloVe file not provided/found — using random embeddings.")
        return matrix, 0

    hits = 0
    with Path(glove_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip().split(" ")
            if len(parts) != embedding_dim + 1:
                continue
            word = parts[0]
            if word in vocab:
                matrix[vocab[word]] = np.asarray(parts[1:], dtype=np.float32)
                hits += 1
    logger.info("Loaded %d/%d vocab vectors from %s", hits, len(vocab), glove_path)
    return matrix, hits


class TextDataset(Dataset):
    """Fixed-length token-ID dataset for BiLSTM training and inference."""

    def __init__(
        self,
        texts: Iterable[str],
        labels: Iterable[int],
        vocab: dict[str, int],
        max_len: int = 256,
    ) -> None:
        unk_id = vocab[UNK_TOKEN]
        self.encoded: list[list[int]] = []
        for text in texts:
            ids = [vocab.get(tok, unk_id) for tok in simple_tokenize(text)[:max_len]]
            if len(ids) < max_len:
                ids.extend([0] * (max_len - len(ids)))
            self.encoded.append(ids)
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.encoded[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM binary classifier with mean+max pooling."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pretrained_embeddings: np.ndarray | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
            self.embedding.weight.requires_grad = not freeze_embeddings

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb = self.dropout(self.embedding(input_ids))
        outputs, _ = self.lstm(emb)
        mask = (input_ids != 0).unsqueeze(-1).float()
        pooled = (outputs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.fc(self.dropout(pooled)).squeeze(-1)
        return logits


@dataclass
class BiLSTMConfig:
    """Hyperparameters for BiLSTM training."""

    embedding_dim: int = 100
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.3
    max_len: int = 256
    max_vocab_size: int = 30000
    batch_size: int = 64
    epochs: int = 8
    lr: float = 1e-3
    patience: int = 2
    seed: int = SEED


@torch.no_grad()
def predict_proba(
    model: BiLSTMClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ground-truth labels and predicted FAKE probabilities."""
    model.eval()
    probs_all, labels_all = [], []
    for input_ids, labels in loader:
        logits = model(input_ids.to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
        probs_all.append(probs)
        labels_all.append(labels.numpy())
    return np.concatenate(labels_all).astype(int), np.concatenate(probs_all)


def train_bilstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
    liar_df: pd.DataFrame | None = None,
    glove_path: Path | None = None,
    cfg: BiLSTMConfig | None = None,
    text_col: str = "text_clean",
    save_dir: Path | None = None,
) -> dict[str, object]:
    """Train BiLSTM with early stopping on validation F1-macro."""
    config = cfg or BiLSTMConfig()
    seed_everything(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = build_vocab(train_df[text_col], max_vocab_size=config.max_vocab_size)
    emb_matrix, glove_hits = load_glove_embeddings(
        vocab=vocab,
        glove_path=glove_path,
        embedding_dim=config.embedding_dim,
        seed=config.seed,
    )

    train_ds = TextDataset(train_df[text_col], train_df["label"], vocab, config.max_len)
    val_ds = TextDataset(val_df[text_col], val_df["label"], vocab, config.max_len)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=False)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
        pretrained_embeddings=emb_matrix,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    criterion = nn.BCEWithLogitsLoss()

    best_f1 = -1.0
    best_state = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        for input_ids, labels in train_loader:
            input_ids, labels = input_ids.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(input_ids), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)

        avg_loss = total_loss / max(len(train_ds), 1)
        y_val, p_val = predict_proba(model, val_loader, device)
        val_metrics = evaluate_binary_predictions(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), **val_metrics})
        logger.info(
            "Epoch %d | loss=%.4f | val_f1_macro=%.4f",
            epoch,
            avg_loss,
            val_metrics["f1_macro"],
        )

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= config.patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    out_dir = Path(save_dir) if save_dir else MODELS_DIR / "bilstm"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "bilstm_best.pt")
    (out_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    y_val, p_val = predict_proba(model, val_loader, device)
    results: dict[str, object] = {
        "model": "bilstm_glove" if glove_hits > 0 else "bilstm_random_init",
        "device": str(device),
        "vocab_size": len(vocab),
        "glove_hits": glove_hits,
        "history": history,
        "val": evaluate_binary_predictions(y_val, p_val),
    }

    if test_df is not None:
        test_loader = DataLoader(
            TextDataset(test_df[text_col], test_df["label"], vocab, config.max_len),
            batch_size=config.batch_size,
        )
        y_t, p_t = predict_proba(model, test_loader, device)
        results["isot_test"] = evaluate_binary_predictions(y_t, p_t)

    if liar_df is not None:
        liar_loader = DataLoader(
            TextDataset(liar_df["text_clean"], liar_df["label"], vocab, config.max_len),
            batch_size=config.batch_size,
        )
        y_l, p_l = predict_proba(model, liar_loader, device)
        results["liar_cross"] = evaluate_binary_predictions(y_l, p_l)

    return results


def main() -> None:
    """CLI entrypoint for BiLSTM training."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "isot_train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "isot_val.csv")
    test_path = PROCESSED_DATA_DIR / "isot_test.csv"
    liar_path = PROCESSED_DATA_DIR / "liar_eval.csv"

    results = train_bilstm(
        train_df=train_df,
        val_df=val_df,
        test_df=pd.read_csv(test_path) if test_path.exists() else None,
        liar_df=pd.read_csv(liar_path) if liar_path.exists() else None,
        glove_path=Path("data/external/glove.6B.100d.txt"),
    )
    out_path = REPORTS_DIR / "bilstm_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved BiLSTM results to %s", out_path)


if __name__ == "__main__":
    main()
