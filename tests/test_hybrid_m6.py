"""Unit tests for Stage 6 — M6 Transformer-Guided Gibbs Sampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dna_utils import reverse_complement
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.models.transformer import load_transformer_checkpoint


@pytest.fixture(scope="module")
def v10_model():
    assert DEFAULT_M6_CHECKPOINT.exists(), f"Missing M6 checkpoint: {DEFAULT_M6_CHECKPOINT}"
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    return model


def _sample_val_sequences(tf_name: str = "MAX", n: int = 8) -> tuple[list[str], list[str], int]:
    df = pd.read_csv("data/synthetic/synthetic_dataset_val.csv")
    sub = df[(df["Is_Positive"] == 1) & (df["TF_Name"] == tf_name)].head(n)
    return (
        sub["Sequence"].tolist(),
        sub["Sequence_ID"].tolist(),
        int(sub["Motif_Length"].iloc[0]),
    )


def test_extract_transformer_priors_shapes_and_rc_symmetry(v10_model):
    seqs, _, w = _sample_val_sequences("CTCF", n=4)
    priors = extract_transformer_priors(seqs, w, v10_model, device="cpu")
    n_valid = len(seqs[0]) - w + 1

    assert len(priors["prior_probs"]) == 4
    assert len(priors["top1_starts"]) == 4
    assert priors["seg_probs"].shape == (4, 128)
    assert priors["presence_probs"].shape == (4,)
    assert np.all((priors["presence_probs"] >= 0.0) & (priors["presence_probs"] <= 1.0))

    for p, top1 in zip(priors["prior_probs"], priors["top1_starts"]):
        assert p.shape == (n_valid,)
        assert np.isclose(p.sum(), 1.0, atol=1e-6)
        assert np.all(p >= 0.0)
        assert 0 <= top1 < n_valid

    # Because M5_V10_D3_BIO is RC-symmetric, prior_probs on reverse_complement(seq)
    # must equal reversed prior_probs on seq!
    rc_seqs = [reverse_complement(s) for s in seqs]
    priors_rc = extract_transformer_priors(rc_seqs, w, v10_model, device="cpu")
    for p_f, p_r in zip(priors["prior_probs"], priors_rc["prior_probs"]):
        assert np.allclose(p_f, p_r[::-1], atol=1e-4)


def test_m6_reproducibility_init_only_and_prior_guided(v10_model):
    seqs, ids, w = _sample_val_sequences("MAX", n=8)
    priors = extract_transformer_priors(seqs, w, v10_model, device="cpu")

    # M6a: prior_weight = 0.0 (init-only)
    r1 = transformer_guided_gibbs(
        seqs, w, precomputed_priors=priors, iterations=60, restarts=2, seed=42, prior_weight=0.0, sequence_ids=ids
    )
    r2 = transformer_guided_gibbs(
        seqs, w, precomputed_priors=priors, iterations=60, restarts=2, seed=42, prior_weight=0.0, sequence_ids=ids
    )
    assert r1["Objective_Score"] == r2["Objective_Score"]
    assert r1["Consensus_Motif"] == r2["Consensus_Motif"]
    assert [p["Predicted_Start"] for p in r1["predictions"]] == [p["Predicted_Start"] for p in r2["predictions"]]

    # M6b: prior_weight = 1.0 (Bayesian prior-guided)
    g1 = transformer_guided_gibbs(
        seqs, w, precomputed_priors=priors, iterations=60, restarts=2, seed=42, prior_weight=1.0, sequence_ids=ids
    )
    g2 = transformer_guided_gibbs(
        seqs, w, precomputed_priors=priors, iterations=60, restarts=2, seed=42, prior_weight=1.0, sequence_ids=ids
    )
    assert g1["Objective_Score"] == g2["Objective_Score"]
    assert np.allclose(g1["PPM"], g2["PPM"])
    assert np.allclose(g1["PPM"].sum(axis=0), 1.0, atol=1e-9)
    assert len(g1["Convergence_History"]) == 61


def test_m6_both_strands_and_output_contract(v10_model):
    seqs, ids, w = _sample_val_sequences("CTCF", n=8)
    seqs[0] = reverse_complement(seqs[0])
    res = transformer_guided_gibbs(
        seqs, w, model=v10_model, iterations=50, restarts=2, seed=7, prior_weight=0.5, both_strands=True, sequence_ids=ids
    )
    assert res["Algorithm"] == "M6_Transformer_Guided_Gibbs"
    assert res["PFM"].shape == (4, w)
    assert res["PPM"].shape == (4, w)
    assert res["PWM"].shape == (4, w)
    assert np.allclose(res["PPM"].sum(axis=0), 1.0, atol=1e-9)
    assert len(res["predictions"]) == len(seqs)
    assert {pred["Strand"] for pred in res["predictions"]} == {"+", "-"}
    for pred, sid, seq in zip(res["predictions"], ids, seqs):
        assert pred["Sequence_ID"] == sid
        assert pred["Strand"] in {"+", "-"}
        assert 0 <= pred["Predicted_Start"] < pred["Predicted_End"] <= 128
        assert pred["Predicted_End"] - pred["Predicted_Start"] == w
        window = seq[pred["Predicted_Start"] : pred["Predicted_End"]]
        expected = reverse_complement(window) if pred["Strand"] == "-" else window
        assert pred["Predicted_Motif"] == expected


def test_m6_invalid_inputs(v10_model):
    seqs, _, w = _sample_val_sequences("MAX", n=4)
    with pytest.raises(ValueError):
        transformer_guided_gibbs(seqs[:1], w, model=v10_model)
    with pytest.raises(ValueError):
        transformer_guided_gibbs(seqs, w, model=v10_model, prior_weight=-0.1)
    with pytest.raises(ValueError):
        transformer_guided_gibbs(seqs, 0, model=v10_model)
    with pytest.raises(ValueError):
        transformer_guided_gibbs(["ACGTXYZ" * 20, seqs[0]], w, model=v10_model)


def test_transformer_priors_mixed_sequence_lengths():
    from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT, extract_transformer_priors
    from src.models.transformer import load_transformer_checkpoint
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT)
    seqs = ['ACGT' * 16, 'TGCA' * 20, 'CGTA' * 16]
    mixed = extract_transformer_priors(seqs, 6, model)
    for i, seq in enumerate(seqs):
        single = extract_transformer_priors([seq], 6, model)
        assert len(mixed['prior_probs'][i]) == len(seq) - 5
        assert np.allclose(mixed['prior_probs'][i], single['prior_probs'][0], atol=1e-6)
        assert np.allclose(mixed['seg_probs'][i], single['seg_probs'][0], atol=1e-6)
