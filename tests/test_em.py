"""Unit tests for M4 — OOPS Expectation-Maximization (EM)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.classical.em import (
    compute_em_objective,
    em_e_step,
    em_m_step,
    expectation_maximization,
    logsumexp,
)
from src.dna_utils import integer_encode, reverse_complement


def test_logsumexp_numerical_stability() -> None:
    # Exact small case
    assert math.isclose(logsumexp(np.array([0.0, 0.0])), math.log(2.0), rel_tol=1e-12)
    # Extreme negative & positive values without underflow/overflow
    assert math.isclose(logsumexp(np.array([-1000.0, -1000.0])), -1000.0 + math.log(2.0), rel_tol=1e-12)
    assert math.isclose(logsumexp(np.array([1000.0, 1000.0])), 1000.0 + math.log(2.0), rel_tol=1e-12)


def test_e_step_and_m_step_hand_calculable() -> None:
    # Sequence "ACGT", motif_length=2 -> windows: "AC" (idx 0), "CG" (idx 1), "GT" (idx 2)
    enc = [integer_encode("ACGT")]
    # Strong preference for "AC"
    ppm = np.array(
        [
            [0.7, 0.1],  # A
            [0.1, 0.7],  # C
            [0.1, 0.1],  # G
            [0.1, 0.1],  # T
        ],
        dtype=np.float64,
    )
    bg = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    posteriors, obs_llr = em_e_step(enc, ppm, bg)
    assert len(posteriors) == 1
    gamma = posteriors[0]
    assert math.isclose(float(gamma.sum()), 1.0, rel_tol=1e-12)

    # Ratios relative to uniform bg:
    # "AC": (0.7*0.7)/(0.25*0.25) = 0.49/0.0625 = 7.84
    # "CG": (0.1*0.1)/(0.25*0.25) = 0.01/0.0625 = 0.16
    # "GT": (0.1*0.1)/(0.25*0.25) = 0.01/0.0625 = 0.16
    w0, w1, w2 = 7.84, 0.16, 0.16
    total_w = w0 + w1 + w2
    np.testing.assert_allclose(gamma, np.array([w0 / total_w, w1 / total_w, w2 / total_w]), atol=1e-12)
    expected_llr = math.log(total_w / 3.0)
    assert math.isclose(obs_llr, expected_llr, rel_tol=1e-12)

    # M-step weighted counts check
    counts, new_ppm = em_m_step(enc, posteriors, motif_length=2, pseudocount=1.0)
    # Pos 0 has A (gamma[0]), C (gamma[1]), G (gamma[2]), T (0)
    np.testing.assert_allclose(counts[:, 0], np.array([gamma[0], gamma[1], gamma[2], 0.0]), atol=1e-12)
    # Pos 1 has A (0), C (gamma[0]), G (gamma[1]), T (gamma[2])
    np.testing.assert_allclose(counts[:, 1], np.array([0.0, gamma[0], gamma[1], gamma[2]]), atol=1e-12)
    np.testing.assert_allclose(new_ppm.sum(axis=0), np.ones(2), atol=1e-12)


def test_em_monotonic_objective_convergence_and_discovery() -> None:
    motif = "CACGTG"
    rng = np.random.default_rng(19)
    bases = np.array(list("ACGT"))
    seqs: list[str] = []
    for _ in range(15):
        bg = "".join(rng.choice(bases, size=40))
        pos = int(rng.integers(0, 40 - len(motif) + 1))
        seqs.append(bg[:pos] + motif + bg[pos + len(motif) :])

    res = expectation_maximization(
        seqs,
        motif_length=6,
        max_iterations=50,
        restarts=3,
        pseudocount=1.0,
        tolerance=1e-4,
        seed=42,
    )
    hist = res["Convergence_History"]
    assert len(hist) >= 2
    # Regularized MAP objective must be monotonically non-decreasing (within 1e-5 rounding)
    for prev_v, next_v in zip(hist[:-1], hist[1:]):
        assert next_v >= prev_v - 1e-5

    np.testing.assert_allclose(res["PPM"].sum(axis=0), np.ones(6), atol=1e-12)
    assert res["Consensus_Motif"] == motif
    assert res["Converged"] is True
    assert len(res["predictions"]) == 15


def test_em_both_strands_and_reproducibility() -> None:
    motif = "GGAACCTT"
    rc_motif = reverse_complement(motif)
    rng = np.random.default_rng(88)
    bases = np.array(list("ACGT"))
    seqs = []
    for i in range(10):
        bg = "".join(rng.choice(bases, size=36))
        planted = motif if i % 2 == 0 else rc_motif
        seqs.append(bg[:12] + planted + bg[12 + len(motif) :])

    res1 = expectation_maximization(
        seqs, motif_length=len(motif), max_iterations=30, restarts=2, seed=42, both_strands=True
    )
    res2 = expectation_maximization(
        seqs, motif_length=len(motif), max_iterations=30, restarts=2, seed=42, both_strands=True
    )
    assert res1["Objective_Score"] == res2["Objective_Score"]
    assert res1["Consensus_Motif"] == res2["Consensus_Motif"]
    assert {p["Strand"] for p in res1["predictions"]}.issubset({"+", "-"})
