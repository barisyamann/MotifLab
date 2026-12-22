"""Unit tests for M2 — PWM / PSSM motif modeling and scanning."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.classical.pwm import (
    build_pfm,
    build_ppm,
    calibrate_pwm_threshold,
    compute_background_probabilities,
    compute_information_content,
    detect_motifs_pwm,
    ppm_to_consensus,
    ppm_to_pwm,
    rc_to_forward_coords,
    scan_sequence_pwm,
    score_window,
)
from src.dna_utils import reverse_complement


def test_hand_calculable_pfm_ppm_pwm_and_consensus() -> None:
    motifs = ["ACGT", "ACGT", "ACAT", "TCGT"]
    pfm = build_pfm(motifs)
    # Pos 0: A=3, T=1; Pos 1: C=4; Pos 2: G=3, A=1; Pos 3: T=4
    expected_pfm = np.array(
        [
            [3, 0, 1, 0],  # A
            [0, 4, 0, 0],  # C
            [0, 0, 3, 0],  # G
            [1, 0, 0, 4],  # T
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(pfm, expected_pfm)

    # Pseudocount = 1.0 -> denominator = 4 + 4*1 = 8
    ppm = build_ppm(motifs, pseudocount=1.0)
    np.testing.assert_allclose(ppm.sum(axis=0), np.ones(4), atol=1e-12)
    assert math.isclose(ppm[0, 0], (3.0 + 1.0) / 8.0, rel_tol=1e-12)
    assert math.isclose(ppm[1, 1], (4.0 + 1.0) / 8.0, rel_tol=1e-12)
    assert ppm_to_consensus(ppm) == "ACGT"

    # Log2-odds against uniform 0.25 background
    bg = np.array([0.25, 0.25, 0.25, 0.25])
    pwm = ppm_to_pwm(ppm, bg)
    assert math.isclose(pwm[0, 0], math.log2(0.5 / 0.25), rel_tol=1e-12)
    assert math.isclose(pwm[1, 1], math.log2(0.625 / 0.25), rel_tol=1e-12)

    # Window score of "ACGT"
    expected_score = (
        math.log2(0.5 / 0.25)
        + math.log2(0.625 / 0.25)
        + math.log2(0.5 / 0.25)
        + math.log2(0.625 / 0.25)
    )
    assert math.isclose(score_window("ACGT", pwm), expected_score, rel_tol=1e-12)

    # Information content must be within [0, 2] bits per column
    ic = compute_information_content(ppm)
    assert np.all((ic >= 0.0) & (ic <= 2.0))


def test_reverse_complement_scanning_and_coordinates() -> None:
    motif = "GGAACC"
    ppm = build_ppm([motif] * 20, pseudocount=0.5)
    pwm = ppm_to_pwm(ppm, compute_background_probabilities(None))

    rc_motif = reverse_complement(motif)  # GGTTCC
    # Plant reverse-complement motif at original indices [5, 11) in length-16 sequence
    seq = "TTTTT" + rc_motif + "AAAAA"
    assert len(seq) == 16

    scan = scan_sequence_pwm(seq, pwm, scan_reverse_complement=True)
    assert scan["best_strand"] == "-"
    assert scan["best_start"] == 5
    assert scan["best_end"] == 11
    assert scan["best_motif"] == motif
    assert reverse_complement(seq[5:11]) == motif

    # Verify rc_to_forward_coords directly
    orig_start, orig_end = rc_to_forward_coords(rc_start=5, motif_length=6, seq_length=16)
    assert (orig_start, orig_end) == (5, 11)


def test_threshold_calibration_and_detection() -> None:
    motif = "CACGTG"
    ppm = build_ppm([motif] * 30, pseudocount=0.5)
    pwm = ppm_to_pwm(ppm, np.array([0.25, 0.25, 0.25, 0.25]))

    val_seqs = [
        "AAAACACGTGTTTT",
        "GGGGCACGTGCCCC",
        "TTTTCACGTGAAAA",
        "ATATATATATATAT",
        "CCCCCCCCCCCCCC",
        "TTTTTTTTTTTTTT",
    ]
    val_labels = [1, 1, 1, 0, 0, 0]
    cal = calibrate_pwm_threshold(val_seqs, val_labels, pwm, scan_reverse_complement=True)
    assert cal["val_f1"] == 1.0

    det = detect_motifs_pwm(
        val_seqs,
        pwm,
        sequence_ids=[f"V{i}" for i in range(6)],
        threshold=cal["threshold"],
        scan_reverse_complement=True,
    )
    preds = det["predictions"]
    assert all(preds[i]["Above_Threshold"] and preds[i]["Predicted_Start"] == 4 for i in range(3))
    assert all((not preds[i]["Above_Threshold"]) and preds[i]["Predicted_Start"] == -1 for i in range(3, 6))


def test_background_probabilities_estimation() -> None:
    bg = compute_background_probabilities(["GGCC", "AATT"])
    np.testing.assert_allclose(bg, np.array([0.25, 0.25, 0.25, 0.25]), atol=1e-12)
    bg_gc = compute_background_probabilities(["GGGGCCCC", "GGCC"])
    np.testing.assert_allclose(bg_gc, np.array([0.0, 0.5, 0.5, 0.0]), atol=1e-12)
    with pytest.raises(ValueError):
        compute_background_probabilities([])
