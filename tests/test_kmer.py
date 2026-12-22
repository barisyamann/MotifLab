"""Unit tests for M1 — Observed K-mer Enrichment Analysis."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.classical.kmer import (
    compute_kmer_enrichment,
    compute_kmer_frequencies,
    count_kmers,
    expected_kmer_frequency,
    extract_kmer_consensus,
    localize_kmer_motif,
    rank_candidate_kmers,
    run_kmer_analysis,
)
from src.dna_utils import reverse_complement


def test_count_kmers_known_counts_and_sparse_storage() -> None:
    seqs = ["ACACGT", "CACGTG"]
    counts = count_kmers(seqs, k=4)
    # ACACGT -> ACAC, CACG, ACGT
    # CACGTG -> CACG, ACGT, CGTG
    assert counts == {"ACAC": 1, "CACG": 2, "ACGT": 2, "CGTG": 1}

    # Long k=21 must only store observed k-mers (never 4^21)
    long_seq = "A" * 30
    long_counts = count_kmers([long_seq], k=21)
    assert len(long_counts) == 1
    assert long_counts["A" * 21] == 10


def test_frequencies_and_enrichment_accuracy() -> None:
    counts = {"ACGT": 4, "AAAA": 1}
    freqs = compute_kmer_frequencies(counts)
    assert math.isclose(freqs["ACGT"], 0.8, rel_tol=1e-9)
    assert math.isclose(freqs["AAAA"], 0.2, rel_tol=1e-9)
    assert math.isclose(sum(freqs.values()), 1.0, rel_tol=1e-9)

    bg = np.array([0.4, 0.1, 0.1, 0.4])
    # Expected prob of ACGT = 0.4 * 0.1 * 0.1 * 0.4 = 0.0016
    exp_acgt = expected_kmer_frequency("ACGT", bg)
    assert math.isclose(exp_acgt, 0.0016, rel_tol=1e-9)

    enrich = compute_kmer_enrichment(counts, bg)
    by_kmer = {r["kmer"]: r for r in enrich}
    assert math.isclose(float(by_kmer["ACGT"]["enrichment_ratio"]), 0.8 / 0.0016, rel_tol=1e-9)
    assert math.isclose(
        float(by_kmer["ACGT"]["log2_enrichment"]),
        math.log2(0.8 / 0.0016),
        rel_tol=1e-9,
    )

    ranked = rank_candidate_kmers(enrich, top_n=2)
    assert extract_kmer_consensus(ranked) == "ACGT"


def test_localize_kmer_motif_forward_and_reverse_complement() -> None:
    motif = "CACGTG"
    # Forward match at [4, 10)
    seq_fwd = "TTTTCACGTGAAAA"
    # Non-palindromic motif on reverse strand
    motif_np = "GGAACC"
    rc_motif_np = reverse_complement(motif_np)  # GGTTCC
    seq_rc = "AAAA" + rc_motif_np + "TTTT"  # rc motif spans [4, 10)

    preds_fwd = localize_kmer_motif([seq_fwd], motif, sequence_ids=["S1"])
    assert preds_fwd[0]["Predicted_Start"] == 4
    assert preds_fwd[0]["Predicted_End"] == 10
    assert preds_fwd[0]["Predicted_Motif"] == motif
    assert preds_fwd[0]["Strand"] == "+"
    assert preds_fwd[0]["Score"] == 1.0

    preds_rc = localize_kmer_motif(
        [seq_rc], motif_np, sequence_ids=["S2"], scan_reverse_complement=True
    )
    assert preds_rc[0]["Predicted_Start"] == 4
    assert preds_rc[0]["Predicted_End"] == 10
    assert preds_rc[0]["Predicted_Motif"] == motif_np
    assert preds_rc[0]["Strand"] == "-"
    assert preds_rc[0]["Score"] == 1.0


def test_kmer_invalid_k_values() -> None:
    seqs = ["ACGTACGT"]
    with pytest.raises(ValueError):
        count_kmers(seqs, k=0)
    with pytest.raises(ValueError):
        count_kmers(seqs, k=-3)
    with pytest.raises(ValueError):
        count_kmers(seqs, k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        count_kmers(seqs, k=9)
    with pytest.raises(ValueError):
        count_kmers([], k=4)


def test_run_kmer_analysis_end_to_end() -> None:
    seqs = [
        "TTTTCACGTGAAAA",
        "GGGGCACGTGCCCC",
        "AAAACACGTGTTTT",
    ]
    res = run_kmer_analysis(seqs, k=6, sequence_ids=["A", "B", "C"])
    assert res["Consensus_Motif"] == "CACGTG"
    assert len(res["predictions"]) == 3
    for pred in res["predictions"]:
        assert pred["Predicted_Start"] == 4
        assert pred["Predicted_End"] == 10
        assert pred["Algorithm"] == "K-mer"
