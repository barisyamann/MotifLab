"""Unit tests for DNA processing utilities, device detection, and random seeding."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import get_device, get_device_info, set_random_seed
from src.dna_utils import (
    complement,
    create_motif_mask,
    gc_content,
    generate_kmers,
    hamming_distance,
    integer_encode,
    one_hot_encode,
    read_fasta,
    reverse_complement,
    sliding_window,
    validate_sequence,
    write_fasta,
)


def test_validate_sequence_normal_and_edge_cases() -> None:
    assert validate_sequence("ACGT") is True
    assert validate_sequence("acgtN") is True
    assert validate_sequence("ACGTN", allow_n=False) is False
    assert validate_sequence("") is False
    assert validate_sequence("ACGTX") is False
    assert validate_sequence("ACG1T") is False
    assert validate_sequence("AC GT") is False


def test_complement_and_reverse_complement() -> None:
    assert complement("ACGTN") == "TGCAN"
    assert complement("acgt") == "TGCA"
    assert reverse_complement("AACGTT") == "AACGTT"  # palindrome
    assert reverse_complement("ATGC") == "GCAT"
    assert reverse_complement("ACGTN") == "NACGT"

    with pytest.raises(ValueError):
        complement("")
    with pytest.raises(ValueError):
        reverse_complement("ACGTZ")


def test_gc_content() -> None:
    assert gc_content("GGCC") == pytest.approx(1.0)
    assert gc_content("AATT") == pytest.approx(0.0)
    assert gc_content("ACGT") == pytest.approx(0.5)
    assert gc_content("ACGTNN", ignore_n=True) == pytest.approx(0.5)
    assert gc_content("ACGTNN", ignore_n=False) == pytest.approx(2.0 / 6.0)

    with pytest.raises(ValueError):
        gc_content("NNNN", ignore_n=True)
    with pytest.raises(ValueError):
        gc_content("")


def test_one_hot_and_integer_encode() -> None:
    seq = "ACGTN"
    int_arr = integer_encode(seq)
    assert int_arr.shape == (5,)
    assert int_arr.dtype == np.int64
    assert np.array_equal(int_arr, np.array([0, 1, 2, 3, 4], dtype=np.int64))

    oh = one_hot_encode(seq)
    assert oh.shape == (5, 4)
    assert oh.dtype == np.float32
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert np.allclose(oh, expected)

    oh_uniform_n = one_hot_encode("AN", n_value=0.25)
    assert np.allclose(oh_uniform_n[1], np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32))

    with pytest.raises(ValueError):
        one_hot_encode("ACGT!")


def test_sliding_window_boundaries() -> None:
    seq = "ACGTAC"
    windows = sliding_window(seq, window_size=3, step=1)
    assert windows == [
        (0, 3, "ACG"),
        (1, 4, "CGT"),
        (2, 5, "GTA"),
        (3, 6, "TAC"),
    ]
    assert sliding_window(seq, window_size=6, step=1) == [(0, 6, "ACGTAC")]
    assert sliding_window(seq, window_size=7, step=1) == []
    assert sliding_window(seq, window_size=2, step=2) == [
        (0, 2, "AC"),
        (2, 4, "GT"),
        (4, 6, "AC"),
    ]

    with pytest.raises(ValueError):
        sliding_window(seq, window_size=0)
    with pytest.raises(ValueError):
        sliding_window(seq, window_size=2, step=0)


def test_generate_kmers() -> None:
    assert generate_kmers("ACGTNAA", k=3, include_n=False) == ["ACG", "CGT"]
    assert generate_kmers("ACGTNAA", k=3, include_n=True) == [
        "ACG",
        "CGT",
        "GTN",
        "TNA",
        "NAA",
    ]


def test_hamming_distance() -> None:
    assert hamming_distance("ACGT", "ACGT") == 0
    assert hamming_distance("ACGT", "TGCA") == 4
    assert hamming_distance("ACGT", "ACGA") == 1
    assert hamming_distance("acgt", "ACGT") == 0

    with pytest.raises(ValueError):
        hamming_distance("ACG", "ACGT")
    with pytest.raises(ValueError):
        hamming_distance("ACGX", "ACGT")


def test_create_motif_mask_zero_based_end_exclusive() -> None:
    mask = create_motif_mask(seq_length=20, start=5, end=11)
    assert mask.shape == (20,)
    assert mask.dtype == np.int8
    assert int(mask.sum()) == 6
    assert np.all(mask[5:11] == 1)
    assert np.all(mask[:5] == 0)
    assert np.all(mask[11:] == 0)

    neg_mask_none = create_motif_mask(seq_length=16, start=None, end=None)
    assert int(neg_mask_none.sum()) == 0

    neg_mask_minus = create_motif_mask(seq_length=16, start=-1, end=-1)
    assert int(neg_mask_minus.sum()) == 0

    with pytest.raises(ValueError):
        create_motif_mask(seq_length=10, start=5, end=5)
    with pytest.raises(ValueError):
        create_motif_mask(seq_length=10, start=8, end=12)
    with pytest.raises(ValueError):
        create_motif_mask(seq_length=10, start=-1, end=5)


def test_fasta_roundtrip_multiple_records(tmp_path: Path) -> None:
    fasta_path = tmp_path / "sample.fa"
    records = [
        ("seq_1 | CTCF", "ACGT" * 25),
        ("seq_2 | REST", "GGGAAACCCTTT"),
        ("seq_3 | MAX", "CACGTG"),
    ]
    write_fasta(records, fasta_path, line_width=20)
    loaded = read_fasta(fasta_path)
    assert loaded == records


def test_fasta_malformed_raises(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.fa"
    bad_path.write_text("ACGTACGT\n>seq1\nAAAA\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_fasta(bad_path)

    empty_seq_path = tmp_path / "empty_seq.fa"
    empty_seq_path.write_text(">seq1\n>seq2\nACGT\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_fasta(empty_seq_path)


def test_reproducible_random_seed_and_device_detection() -> None:
    set_random_seed(42)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5)
    th_a = torch.rand(5)

    set_random_seed(42)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5)
    th_b = torch.rand(5)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(th_a, th_b)

    info = get_device_info()
    assert info["cpu_available"] is True
    assert info["selected_device"] in {"cpu", "mps", "cuda"}
    assert isinstance(get_device(), torch.device)
