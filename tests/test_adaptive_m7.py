"""Unit tests for M7 Adaptive Transformer-Guided Gibbs Sampling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.hybrid.adaptive_gibbs import (
    adaptive_beta_schedule,
    adaptive_transformer_guided_gibbs,
    compute_group_prior_confidence,
)
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.models.transformer import load_transformer_checkpoint


def test_confidence_and_adaptive_beta_schedule():
    # Sharp high-confidence prior -> high beta
    sharp = np.zeros(114, dtype=np.float64)
    sharp[50] = 0.99
    sharp += 0.01 / 114
    sharp /= sharp.sum()
    c_high = compute_group_prior_confidence([sharp, sharp], np.array([0.95, 0.92]))
    assert c_high["group_confidence"] > 0.70
    b0_hi = adaptive_beta_schedule(0, 600, c_high["group_confidence"])
    b1_hi = adaptive_beta_schedule(600, 600, c_high["group_confidence"])
    assert b0_hi >= b1_hi > 0.5

    # Flat low-confidence prior -> beta drops to 0.0
    flat = np.full(114, 1.0 / 114.0, dtype=np.float64)
    c_low = compute_group_prior_confidence([flat, flat], np.array([0.20, 0.25]))
    assert c_low["group_confidence"] < 0.05
    assert adaptive_beta_schedule(0, 600, c_low["group_confidence"]) == 0.0


def test_m7_reproducibility_and_output_contract():
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    df = pd.read_csv("data/synthetic/synthetic_dataset_val.csv")
    sub = df[(df["Is_Positive"] == 1) & (df["TF_Name"] == "CTCF")].head(8)
    seqs = sub["Sequence"].tolist()
    ids = sub["Sequence_ID"].tolist()

    r1 = adaptive_transformer_guided_gibbs(seqs, 15, model=model, iterations=60, restarts=2, seed=42, sequence_ids=ids)
    r2 = adaptive_transformer_guided_gibbs(seqs, 15, model=model, iterations=60, restarts=2, seed=42, sequence_ids=ids)
    assert r1["Algorithm"] == "M7_Adaptive_Transformer_Gibbs"
    assert r1["Objective_Score"] == r2["Objective_Score"]
    assert r1["Consensus_Motif"] == r2["Consensus_Motif"]
    assert np.allclose(r1["PPM"].sum(axis=0), 1.0, atol=1e-9)
    assert 0.0 <= r1["Beta_End"] <= r1["Beta_Start"] <= 1.0
