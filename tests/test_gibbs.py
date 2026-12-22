"""Unit tests for M3 — OOPS Gibbs Sampling."""

from __future__ import annotations

import numpy as np
import pytest

from src.classical.gibbs import (
    compute_leave_one_out_pfm,
    gibbs_sampling,
    scores_to_sampling_probs,
    validate_initial_positions,
)
from src.dna_utils import integer_encode, reverse_complement


def _make_toy_planted_sequences(motif: str = "CACGTG", n_seqs: int = 12, seed: int = 123) -> tuple[list[str], list[int]]:
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    seqs: list[str] = []
    starts: list[int] = []
    for _ in range(n_seqs):
        bg = "".join(rng.choice(bases, size=40))
        pos = int(rng.integers(0, 40 - len(motif) + 1))
        seqs.append(bg[:pos] + motif + bg[pos + len(motif) :])
        starts.append(pos)
    return seqs, starts


def test_scores_to_sampling_probs_base2_and_stability() -> None:
    # Difference of 1.0 in log2 score means factor of 2 in probability
    probs = scores_to_sampling_probs(np.array([0.0, 1.0, 2.0]))
    np.testing.assert_allclose(probs, np.array([1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0]), atol=1e-12)
    assert np.isclose(probs.sum(), 1.0, atol=1e-12)

    # Extreme large / negative scores must remain finite and normalized
    probs_extreme = scores_to_sampling_probs(np.array([-5000.0, -4999.0, -4998.0]))
    np.testing.assert_allclose(probs_extreme, np.array([1.0 / 7.0, 2.0 / 7.0, 4.0 / 7.0]), atol=1e-12)


def test_compute_leave_one_out_pfm() -> None:
    windows = np.stack([integer_encode("ACGT"), integer_encode("ACGT"), integer_encode("TTTT")])
    # Excluding index 2 ("TTTT") leaves two copies of "ACGT"
    pfm_loo = compute_leave_one_out_pfm(windows, exclude_idx=2)
    expected = np.array(
        [
            [2, 0, 0, 0],
            [0, 2, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 2],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(pfm_loo, expected)


def test_gibbs_seed_reproducibility_best_tracking_and_history() -> None:
    seqs, _ = _make_toy_planted_sequences("CACGTG", n_seqs=10, seed=7)
    res1 = gibbs_sampling(seqs, motif_length=6, iterations=120, restarts=2, pseudocount=1.0, seed=42)
    res2 = gibbs_sampling(seqs, motif_length=6, iterations=120, restarts=2, pseudocount=1.0, seed=42)

    assert res1["Consensus_Motif"] == res2["Consensus_Motif"]
    assert res1["Objective_Score"] == res2["Objective_Score"]
    assert res1["Convergence_History"] == res2["Convergence_History"]
    assert len(res1["Convergence_History"]) == 121  # initial + 120 iterations
    assert np.isclose(res1["Objective_Score"], max(res1["Convergence_History"]), atol=1e-5)
    assert res1["Iteration_Count"] == 120
    assert np.isclose(res1["Sweep_Count"], 12.0, atol=1e-6)
    np.testing.assert_allclose(res1["PPM"].sum(axis=0), np.ones(6), atol=1e-12)


def test_gibbs_external_initialization_and_validation() -> None:
    seqs, true_starts = _make_toy_planted_sequences("CACGTG", n_seqs=8, seed=11)
    # Valid external initialization
    res = gibbs_sampling(
        seqs,
        motif_length=6,
        iterations=40,
        restarts=1,
        pseudocount=1.0,
        seed=42,
        initial_positions=true_starts,
    )
    assert res["Consensus_Motif"] == "CACGTG"
    # Invalid length
    with pytest.raises(ValueError):
        validate_initial_positions([0, 1], [40, 40, 40], motif_length=6)
    # Negative position
    with pytest.raises(ValueError):
        gibbs_sampling(seqs, motif_length=6, initial_positions=[-1] + true_starts[1:])
    # Out-of-bounds position (> L - W = 34)
    with pytest.raises(ValueError):
        gibbs_sampling(seqs, motif_length=6, initial_positions=[35] + true_starts[1:])
    # Non-integer / bool position
    with pytest.raises(ValueError):
        gibbs_sampling(seqs, motif_length=6, initial_positions=[True] + true_starts[1:])  # type: ignore[list-item]


def test_gibbs_both_strands_support() -> None:
    motif = "GGAACCTT"
    rc_motif = reverse_complement(motif)
    rng = np.random.default_rng(55)
    bases = np.array(list("ACGT"))
    seqs: list[str] = []
    for i in range(10):
        bg = "".join(rng.choice(bases, size=36))
        pos = 10
        planted = motif if i % 2 == 0 else rc_motif
        seqs.append(bg[:pos] + planted + bg[pos + len(motif) :])

    res = gibbs_sampling(
        seqs, motif_length=len(motif), iterations=150, restarts=2, seed=42, both_strands=True
    )
    assert len(res["predictions"]) == 10
    assert {p["Strand"] for p in res["predictions"]}.issubset({"+", "-"})
