"""Unit tests for JASPAR PFM parsing, PPM conversion, consensus, and sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.jaspar_loader import (
    compute_information_content,
    load_jaspar_profile,
    parse_jaspar_pfm,
    pfm_to_ppm,
    ppm_to_consensus,
    sample_motif_from_ppm,
)

SAMPLE_JASPAR = """>MA0058.3 MAX
A  [   240    950     10     10     10     10     10     10    120    200 ]
C  [   260     20    960     10    960     10     10     10    200    250 ]
G  [   250     15     15    970     15     10    960     20    500    300 ]
T  [   250     15     15     10     15    970     20    960    180    250 ]
"""


def test_parse_jaspar_pfm_valid(tmp_path: Path) -> None:
    pfm_file = tmp_path / "MA0058.3.jaspar"
    pfm_file.write_text(SAMPLE_JASPAR, encoding="utf-8")

    jaspar_id, tf_name, pfm = parse_jaspar_pfm(pfm_file)
    assert jaspar_id == "MA0058.3"
    assert tf_name == "MAX"
    assert pfm.shape == (4, 10)
    assert pfm[0, 1] == pytest.approx(950.0)
    assert pfm[2, 3] == pytest.approx(970.0)


def test_parse_jaspar_pfm_malformed(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jaspar"
    bad_file.write_text(">MA9999.1 BAD\nA [ 1 2 ]\nC [ 1 ]\nG [ 1 2 ]\nT [ 1 2 ]\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_jaspar_pfm(bad_file)


def test_pfm_to_ppm_and_consensus() -> None:
    pfm = np.array(
        [
            [100.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0],
            [0.0, 0.0, 100.0, 0.0],
            [0.0, 0.0, 0.0, 100.0],
        ],
        dtype=np.float64,
    )
    ppm = pfm_to_ppm(pfm, pseudocount=0.5)
    assert ppm.shape == (4, 4)
    assert np.allclose(ppm.sum(axis=0), np.ones(4))
    assert np.all(ppm > 0.0)
    assert ppm[0, 0] == pytest.approx(100.5 / 102.0)
    assert ppm_to_consensus(ppm) == "ACGT"

    with pytest.raises(ValueError):
        pfm_to_ppm(pfm, pseudocount=-0.1)


def test_compute_information_content() -> None:
    uniform = np.full((4, 3), 0.25, dtype=np.float64)
    assert np.allclose(compute_information_content(uniform), np.zeros(3), atol=1e-6)

    deterministic = np.eye(4, dtype=np.float64)
    assert np.allclose(compute_information_content(deterministic), np.full(4, 2.0), atol=1e-6)


def test_sample_motif_from_ppm_reproducibility_and_distribution() -> None:
    # Deterministic PPM -> always samples "ACGT"
    det_ppm = np.eye(4, dtype=np.float64)
    rng = np.random.default_rng(42)
    for _ in range(10):
        assert sample_motif_from_ppm(det_ppm, rng) == "ACGT"

    # Reproducibility with same seed
    soft_ppm = np.array(
        [
            [0.7, 0.1, 0.1, 0.1],
            [0.1, 0.7, 0.1, 0.1],
            [0.1, 0.1, 0.7, 0.1],
            [0.1, 0.1, 0.1, 0.7],
        ],
        dtype=np.float64,
    )
    s1 = [sample_motif_from_ppm(soft_ppm, np.random.default_rng(123 + i)) for i in range(5)]
    s2 = [sample_motif_from_ppm(soft_ppm, np.random.default_rng(123 + i)) for i in range(5)]
    assert s1 == s2
    assert all(len(m) == 4 for m in s1)


def test_load_jaspar_profile(tmp_path: Path) -> None:
    pfm_file = tmp_path / "MA0058.3.jaspar"
    pfm_file.write_text(SAMPLE_JASPAR, encoding="utf-8")

    profile = load_jaspar_profile(pfm_file, pseudocount=0.5)
    assert profile.jaspar_id == "MA0058.3"
    assert profile.base_id == "MA0058"
    assert profile.version == "3"
    assert profile.tf_name == "MAX"
    assert profile.motif_length == 10
    assert len(profile.consensus) == 10
    assert np.allclose(profile.ppm.sum(axis=0), np.ones(10))
