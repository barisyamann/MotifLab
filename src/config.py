"""Configuration, device detection, and random seed management for MotifLab."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from src.dna_utils import BASE_TO_INT

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
JASPAR_DIR = DATA_DIR / "jaspar"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
ENCODE_DIR = DATA_DIR / "encode"
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_ANALYSIS_DIR = RESULTS_DIR / "dataset_analysis"
REPORTS_DIR = PROJECT_ROOT / "reports"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
TRANSFORMER_RESULTS_DIR = RESULTS_DIR / "transformer"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# JASPAR IDs used in the terminal and web demos.
TRAINING_TF_PROFILES = {
    "MAX": "MA0058.4",
    "CTCF": "MA0139.2",
    "REST": "MA0138.2",
}

# Default reproducibility and dataset parameters
RANDOM_SEED = 42
SEQUENCE_LENGTH = 128
TOTAL_SYNTHETIC_SEQUENCES = 3000
POSITIVE_RATIO = 0.80
NEGATIVE_RATIO = 0.20
BACKGROUND_GC_CONTENT = 0.50
MUTATION_RATES = (0.0, 0.10, 0.20, 0.30)
SPLIT_COUNTS = {
    "train": 2100,
    "val": 450,
    "test": 450,
}
DEFAULT_PSEUDOCOUNT = 0.5
ENCODE_TARGET_PEAKS_PER_TF = 200
ENCODE_MAX_N_FRACTION = 0.05

# Evaluation defaults (Stage 5)
MIN_PROFILE_OVERLAP_FRACTION = 0.80

# DNA token vocabulary (Stage 6). Single source of truth shared with
# ``src.dna_utils.integer_encode``: A=0, C=1, G=2, T=3, N=4.
TOKEN_TO_ID: dict[str, int] = dict(BASE_TO_INT)
ID_TO_TOKEN: dict[int, str] = {idx: base for base, idx in TOKEN_TO_ID.items()}
VOCAB_SIZE = len(TOKEN_TO_ID)

# M5 Custom Transformer Encoder defaults
TRANSFORMER_CONFIG: dict[str, int | float] = {
    "vocab_size": VOCAB_SIZE,
    "seq_length": SEQUENCE_LENGTH,
    "d_model": 32,
    "n_heads": 2,
    "n_layers": 1,
    "d_ff": 64,
    "dropout": 0.1,
}

TRAINING_CONFIG: dict[str, int | float | str] = {
    "batch_size": 64,
    "max_epochs": 15,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 3,
    "seed": RANDOM_SEED,
    "grad_clip_norm": 1.0,
    "rc_augment_prob": 0.5,
    "epoch_eval_threshold": 0.5,
    "checkpoint_metric": "val_loss",
}


def get_device(preferred: str | None = None) -> torch.device:
    """Detect and return the best available compute device (CUDA, MPS, or CPU).

    If ``preferred`` is provided (``"cuda"``, ``"mps"``, or ``"cpu"``), it is used
    when available; otherwise falls back automatically in priority order:
    CUDA -> MPS (Apple Silicon) -> CPU.
    """
    if preferred is not None:
        pref = preferred.lower()
        if pref == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if pref == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if pref == "cpu":
            return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_device_info() -> dict[str, object]:
    """Return a summary of available compute backends and the selected device."""
    selected = get_device()
    return {
        "cpu_available": True,
        "mps_available": bool(torch.backends.mps.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "cuda_available": bool(torch.cuda.is_available()),
        "selected_device": str(selected),
    }


def set_random_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
