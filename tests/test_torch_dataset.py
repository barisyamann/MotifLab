"""Unit tests for Stage 6 PyTorch Dataset, reverse-complement augmentation, and pos_weight."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch

from src.dna_utils import create_motif_mask, reverse_complement
from src.torch_dataset import (
    MotifSequenceDataset,
    apply_rc_augmentation,
    compute_pos_weight,
    create_dataloaders,
)


def test_apply_rc_augmentation_positive_and_negative() -> None:
    # Length 12, motif at [2, 6) -> "ACGT"
    seq = "GGACGTTTTTTT"
    mask = create_motif_mask(12, 2, 6).astype(np.float32)

    rc_seq, rc_mask, new_start, new_end = apply_rc_augmentation(seq, mask, 2, 6, is_positive=True)
    assert rc_seq == reverse_complement(seq)
    assert new_start == 12 - 6 == 6
    assert new_end == 12 - 2 == 10
    expected_mask = create_motif_mask(12, new_start, new_end).astype(np.float32)
    np.testing.assert_array_equal(rc_mask, expected_mask)
    assert rc_seq[new_start:new_end] == reverse_complement(seq[2:6])

    # Negative example: coordinates must stay (-1, -1) and mask all zeros
    neg_mask = np.zeros(12, dtype=np.float32)
    _, rc_neg_mask, ns, ne = apply_rc_augmentation(seq, neg_mask, -1, -1, is_positive=False)
    assert (ns, ne) == (-1, -1)
    assert rc_neg_mask.sum() == 0.0


def test_dataset_rc_augmentation_toggle_and_pos_weight() -> None:
    df = pd.DataFrame(
        [
            {
                "Sequence_ID": "P1",
                "Sequence": "AAAACACGTGTTTTTT",
                "TF_Name": "MAX",
                "Is_Positive": True,
                "Motif_Start": 4,
                "Motif_End": 10,
                "Motif_Length": 6,
                "Mutation_Rate": 0.0,
                "Mutation_Count": 0,
                "Actual_Mutation_Rate": 0.0,
                "Motif_Mask": "0000111111000000",
            },
            {
                "Sequence_ID": "N1",
                "Sequence": "CCCCCCCCCCCCCCCC",
                "TF_Name": "NONE",
                "Is_Positive": False,
                "Motif_Start": -1,
                "Motif_End": -1,
                "Motif_Length": 0,
                "Mutation_Rate": 0.0,
                "Mutation_Count": 0,
                "Actual_Mutation_Rate": 0.0,
                "Motif_Mask": "0" * 16,
            },
        ]
    )
    ds_no_aug = MotifSequenceDataset(df=df, augment_rc=False, seq_length=16)
    item0 = ds_no_aug[0]
    assert item0["tokens"].shape == (16,) and item0["tokens"].dtype == torch.long
    assert item0["mask"].shape == (16,) and item0["mask"].dtype == torch.float32
    assert item0["augmented_rc"] is False
    assert (item0["motif_start"], item0["motif_end"]) == (4, 10)

    # Always RC-augmented (rc_prob=1.0)
    ds_rc = MotifSequenceDataset(df=df, augment_rc=True, rc_prob=1.0, seq_length=16)
    item_pos = ds_rc[0]
    item_neg = ds_rc[1]
    assert item_pos["augmented_rc"] is True
    assert (item_pos["motif_start"], item_pos["motif_end"]) == (16 - 10, 16 - 4)
    assert (item_neg["motif_start"], item_neg["motif_end"]) == (-1, -1)

    # Positive class weight = neg_bases / pos_bases = (32 - 6) / 6 = 26 / 6
    pw, pos_b, neg_b = compute_pos_weight(ds_no_aug)
    assert (pos_b, neg_b) == (6, 26)
    assert math.isclose(pw, 26.0 / 6.0, rel_tol=1e-9)


def test_create_dataloaders_existing_splits() -> None:
    bundle = create_dataloaders(batch_size=32, rc_augment_prob=0.5, seed=42)
    assert len(bundle["train_dataset"]) == 2100
    assert len(bundle["val_dataset"]) == 450
    assert len(bundle["test_dataset"]) == 450
    assert bundle["train_dataset"].augment_rc is True
    assert bundle["val_dataset"].augment_rc is False
    assert bundle["test_dataset"].augment_rc is False

    batch = next(iter(bundle["val_loader"]))
    assert batch["tokens"].shape == (32, 128)
    assert batch["mask"].shape == (32, 128)
