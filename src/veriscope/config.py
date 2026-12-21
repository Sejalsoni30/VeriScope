"""Central configuration and reproducibility helpers for VeriScope.

Works identically on local machines (VS Code) and Google Colab without
hardcoding OS-specific paths or leaking secrets.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# Project root resolved relative to this file: src/veriscope/config.py -> repo root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Standard directory layout
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

# Global defaults (overrideable via environment variables)
SEED: int = int(os.getenv("VERISCOPE_SEED", "42"))
UNCERTAIN_THRESHOLD: float = float(os.getenv("UNCERTAIN_THRESHOLD", "0.60"))
MAX_SEQ_LENGTH: int = int(os.getenv("MAX_SEQ_LENGTH", "256"))


def ensure_directories() -> None:
    """Create expected project directories if they do not already exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        EXTERNAL_DATA_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        # Allows lightweight data/classical scripts to run without PyTorch.
        pass
