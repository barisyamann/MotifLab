"""Unit test for In-Silico Mutagenesis (ISM) explainability module."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.explainability import compute_in_silico_mutagenesis
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.models.transformer import load_transformer_checkpoint


def test_in_silico_mutagenesis_shapes_and_causal_peak():
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    df = pd.read_csv("data/synthetic/synthetic_dataset_val.csv")
    row = df[(df["Is_Positive"] == 1) & (df["TF_Name"] == "CTCF") & (df["Mutation_Rate"] == 0.0)].iloc[0]
    seq = str(row["Sequence"])
    s, e = int(row["Motif_Start"]), int(row["Motif_End"])

    ism = compute_in_silico_mutagenesis(seq, model, target_interval=(s, e), device="cpu")
    assert ism["delta_matrix"].shape == (4, 128)
    assert ism["importance"].shape == (128,)
    assert np.all(np.isfinite(ism["delta_matrix"]))
    # Causal importance inside the true CTCF motif must exceed flanking background importance
    in_imp = float(np.mean(np.abs(ism["importance"][s:e])))
    out_mask = np.ones(128, dtype=bool)
    out_mask[s:e] = False
    out_imp = float(np.mean(np.abs(ism["importance"][out_mask])))
    assert in_imp > 3.0 * out_imp, f"Expected motif ISM importance > 3x flank, got {in_imp:.4f} vs {out_imp:.4f}"
