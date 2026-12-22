"""Stage 6 — PyTorch Dataset and DataLoader utilities for M5 Custom Transformer.

Uses the existing synthetic train / validation / test CSV splits without modifying
any dataset files. Reverse-complement augmentation is applied ONLY during training
(``augment_rc=True``, default probability ``0.5``) and simultaneously reverses the
binary motif mask and transforms positive ``[start, end)`` coordinates while leaving
negative coordinates ``(-1, -1)`` unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import RANDOM_SEED, SEQUENCE_LENGTH, SYNTHETIC_DIR, TOKEN_TO_ID
from src.dna_utils import integer_encode, reverse_complement


def apply_rc_augmentation(
    sequence: str,
    mask: np.ndarray,
    motif_start: int,
    motif_end: int,
    is_positive: bool,
) -> tuple[str, np.ndarray, int, int]:
    """Reverse-complement a DNA sequence and consistently transform its mask and coordinates.

    Coordinate transformation for positive examples:
        ``New_Start = Sequence_Length - Old_End``
        ``New_End   = Sequence_Length - Old_Start``
    For negative examples, coordinates remain ``(-1, -1)``.
    """
    seq_len = len(sequence)
    rc_seq = reverse_complement(sequence)
    rc_mask = mask[::-1].copy()
    if is_positive and motif_start >= 0 and motif_end > motif_start:
        new_start = seq_len - motif_end
        new_end = seq_len - motif_start
    else:
        new_start, new_end = -1, -1
    return rc_seq, rc_mask, new_start, new_end


class MotifSequenceDataset(Dataset):
    """PyTorch Dataset backed by a MotifLab synthetic split CSV (fixed length 128)."""

    def __init__(
        self,
        csv_path: str | Path | None = None,
        df: pd.DataFrame | None = None,
        augment_rc: bool = False,
        rc_prob: float = 0.5,
        seed: int = RANDOM_SEED,
        seq_length: int = SEQUENCE_LENGTH,
    ) -> None:
        if df is None:
            if csv_path is None:
                raise ValueError("Either csv_path or df must be provided.")
            data = pd.read_csv(csv_path, dtype={"Motif_Mask": str}, keep_default_na=False)
        else:
            data = df.reset_index(drop=True).copy()

        if not (0.0 <= rc_prob <= 1.0):
            raise ValueError(f"rc_prob must be in [0, 1], got {rc_prob}.")

        self.df = data.reset_index(drop=True)
        self.augment_rc = bool(augment_rc)
        self.rc_prob = float(rc_prob)
        self.seq_length = int(seq_length)
        self._rng = np.random.default_rng(seed)

        self.sequences: list[str] = self.df["Sequence"].astype(str).tolist()
        self.sequence_ids: list[str] = self.df["Sequence_ID"].astype(str).tolist()
        self.tf_names: list[str] = self.df["TF_Name"].astype(str).tolist()
        self.is_positive: list[bool] = [bool(v) for v in self.df["Is_Positive"].tolist()]
        self.motif_starts: list[int] = self.df["Motif_Start"].astype(int).tolist()
        self.motif_ends: list[int] = self.df["Motif_End"].astype(int).tolist()
        self.motif_lengths: list[int] = self.df["Motif_Length"].astype(int).tolist()
        self.mutation_rates: list[float] = self.df["Mutation_Rate"].astype(float).tolist()
        self.mutation_counts: list[int] = (
            self.df["Mutation_Count"].astype(int).tolist()
            if "Mutation_Count" in self.df.columns
            else [0] * len(self.df)
        )
        self.actual_mutation_rates: list[float] = (
            self.df["Actual_Mutation_Rate"].astype(float).tolist()
            if "Actual_Mutation_Rate" in self.df.columns
            else [0.0] * len(self.df)
        )

        # Pre-encode sequences into a contiguous (N, L) int64 array for fast indexing
        self.encoded_sequences: np.ndarray = np.stack(
            [integer_encode(seq) for seq in self.sequences], axis=0
        )
        # Pre-parse binary masks to float32 numpy arrays of shape (N, L)
        self.masks: list[np.ndarray] = []
        for m_str in self.df["Motif_Mask"].astype(str).tolist():
            if len(m_str) != self.seq_length:
                raise ValueError(
                    f"Expected motif mask length {self.seq_length}, got {len(m_str)}."
                )
            arr = np.fromiter((int(ch) for ch in m_str), dtype=np.float32, count=self.seq_length)
            self.masks.append(arr)
        self._masks_array: np.ndarray = np.stack(self.masks, axis=0)

        # Verify sequence lengths match fixed seq_length
        for idx, seq in enumerate(self.sequences):
            if len(seq) != self.seq_length:
                raise ValueError(
                    f"Sequence {idx} has length {len(seq)}, expected {self.seq_length}."
                )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        tokens = self.encoded_sequences[idx].copy()
        mask = self._masks_array[idx].copy()
        start = self.motif_starts[idx]
        end = self.motif_ends[idx]
        is_pos = self.is_positive[idx]
        did_rc = False

        if self.augment_rc and float(self._rng.random()) < self.rc_prob:
            # Fast integer-array reverse complement: A(0)<->T(3), C(1)<->G(2), N(4)->N(4)
            rev = tokens[::-1]
            tokens = np.where(rev < 4, 3 - rev, rev).copy()
            mask = mask[::-1].copy()
            if is_pos and start >= 0 and end > start:
                new_start = self.seq_length - end
                new_end = self.seq_length - start
                start, end = new_start, new_end
            else:
                start, end = -1, -1
            did_rc = True

        start_target = int(start) if (is_pos and start >= 0) else self.seq_length
        # Inclusive end index (end - 1) in [0, L-1] for positives, -100 ignore_index for negatives
        end_target = int(end - 1) if (is_pos and start >= 0 and end > start) else -100
        start_pos_only_target = int(start) if (is_pos and start >= 0) else -100
        return {
            "tokens": torch.from_numpy(tokens).long(),
            "mask": torch.from_numpy(mask).float(),
            "start_target": torch.tensor(start_target, dtype=torch.long),
            "start_pos_target": torch.tensor(start_pos_only_target, dtype=torch.long),
            "end_pos_target": torch.tensor(end_target, dtype=torch.long),
            "presence_target": torch.tensor(1.0 if is_pos else 0.0, dtype=torch.float32),
            "sequence_id": self.sequence_ids[idx],
            "tf_name": self.tf_names[idx],
            "is_positive": is_pos,
            "motif_start": start,
            "motif_end": end,
            "motif_length": self.motif_lengths[idx],
            "mutation_rate": self.mutation_rates[idx],
            "mutation_count": self.mutation_counts[idx],
            "actual_mutation_rate": self.actual_mutation_rates[idx],
            "augmented_rc": did_rc,
        }


def compute_pos_weight(train_dataset: MotifSequenceDataset) -> tuple[float, int, int]:
    """Compute ``Negative_Base_Count / Positive_Base_Count`` strictly from training masks.

    Returns:
        Tuple ``(pos_weight, positive_base_count, negative_base_count)``.
    """
    all_masks = np.stack(train_dataset.masks, axis=0)
    pos_bases = int(np.sum(all_masks > 0.5))
    neg_bases = int(all_masks.size - pos_bases)
    if pos_bases <= 0:
        raise ValueError("Training dataset contains zero positive motif bases.")
    return float(neg_bases / pos_bases), pos_bases, neg_bases


def create_dataloaders(
    synthetic_dir: str | Path = SYNTHETIC_DIR,
    batch_size: int = 64,
    rc_augment_prob: float = 0.5,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Create train, validation, and test Datasets and DataLoaders from existing CSV splits.

    Reverse-complement augmentation is enabled ONLY on the training dataset.
    """
    syn_dir = Path(synthetic_dir)
    train_ds = MotifSequenceDataset(
        csv_path=syn_dir / "synthetic_dataset_train.csv",
        augment_rc=rc_augment_prob > 0.0,
        rc_prob=rc_augment_prob,
        seed=seed,
    )
    val_ds = MotifSequenceDataset(
        csv_path=syn_dir / "synthetic_dataset_val.csv",
        augment_rc=False,
        rc_prob=0.0,
        seed=seed,
    )
    test_ds = MotifSequenceDataset(
        csv_path=syn_dir / "synthetic_dataset_test.csv",
        augment_rc=False,
        rc_prob=0.0,
        seed=seed,
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return {
        "train_dataset": train_ds,
        "val_dataset": val_ds,
        "test_dataset": test_ds,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "token_to_id": dict(TOKEN_TO_ID),
    }


__all__ = [
    "MotifSequenceDataset",
    "apply_rc_augmentation",
    "compute_pos_weight",
    "create_dataloaders",
]
