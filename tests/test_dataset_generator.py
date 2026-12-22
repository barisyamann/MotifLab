"""Unit tests for the JASPAR-backed synthetic DNA dataset generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.dataset_generator import (
    METADATA_COLUMNS,
    generate_background_sequence,
    generate_controlled_mutation_variants,
    generate_synthetic_dataset,
    mutate_motif,
    save_synthetic_dataset,
)
from src.dna_utils import hamming_distance, read_fasta
from src.jaspar_loader import JasparMotifProfile, pfm_to_ppm, ppm_to_consensus


def _make_mock_profiles() -> list[JasparMotifProfile]:
    specs = [
        ("MA0001.1", "TF_SHORT", "CACGTG"),
        ("MA0002.1", "TF_MED", "CCGGAAGTCC"),
        ("MA0003.1", "TF_LONG", "CCGCGNGGNGGCAG".replace("N", "A")),
    ]
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    profiles: list[JasparMotifProfile] = []
    for jid, name, consensus in specs:
        w = len(consensus)
        pfm = np.full((4, w), 5.0, dtype=np.float64)
        for j, ch in enumerate(consensus):
            pfm[base_map[ch], j] = 95.0
        ppm = pfm_to_ppm(pfm, pseudocount=0.5)
        profiles.append(
            JasparMotifProfile(
                jaspar_id=jid,
                base_id=jid.split(".")[0],
                version=jid.split(".")[1],
                tf_name=name,
                organism="Homo sapiens",
                source_url=f"https://jaspar.elixir.no/matrix/{jid}/",
                pfm_url=f"https://jaspar.elixir.no/api/v1/matrix/{jid}.jaspar",
                motif_length=w,
                consensus=ppm_to_consensus(ppm),
                pfm=pfm,
                ppm=ppm,
                pseudocount=0.5,
            )
        )
    return profiles


def test_generate_background_sequence_length_and_gc() -> None:
    rng = np.random.default_rng(42)
    seq_high_gc = generate_background_sequence(2000, rng, gc_prob=0.8)
    assert len(seq_high_gc) == 2000
    gc_frac = (seq_high_gc.count("G") + seq_high_gc.count("C")) / 2000
    assert 0.75 <= gc_frac <= 0.85


def test_mutate_motif_exact_hamming_distance() -> None:
    rng = np.random.default_rng(7)
    motif = "ACGTACGTAC"  # length 10
    assert mutate_motif(motif, 0.0, rng) == motif
    assert hamming_distance(motif, mutate_motif(motif, 0.1, rng)) == 1
    assert hamming_distance(motif, mutate_motif(motif, 0.2, rng)) == 2
    assert hamming_distance(motif, mutate_motif(motif, 0.3, rng)) == 3


def test_generate_synthetic_dataset_stratification_and_integrity() -> None:
    profiles = _make_mock_profiles()
    df = generate_synthetic_dataset(
        profiles=profiles,
        split_counts={"train": 60, "val": 30, "test": 30},
        seq_length=64,
        positive_ratio=0.8,
        gc_prob=0.5,
        mutation_rates=(0.0, 0.1, 0.2, 0.3),
        seed=42,
    )

    assert list(df.columns) == METADATA_COLUMNS
    assert len(df) == 120
    assert df["Sequence"].nunique() == 120  # zero duplicates / leakage

    # Split counts and pos/neg balance
    assert df["Split"].value_counts().to_dict() == {"train": 60, "val": 30, "test": 30}
    for split_name, expected_total in [("train", 60), ("val", 30), ("test", 30)]:
        sub = df[df["Split"] == split_name]
        assert int(sub["Is_Positive"].sum()) == int(round(expected_total * 0.8))
        pos_sub = sub[sub["Is_Positive"]]
        tf_counts = pos_sub["TF_Name"].value_counts().to_dict()
        assert len(tf_counts) == 3
        assert max(tf_counts.values()) - min(tf_counts.values()) <= 1

    # Row-level coordinate, substring, and mask integrity
    for _, row in df.iterrows():
        seq = str(row["Sequence"])
        mask = str(row["Motif_Mask"])
        assert len(seq) == 64
        assert len(mask) == 64
        if bool(row["Is_Positive"]):
            start, end = int(row["Motif_Start"]), int(row["Motif_End"])
            assert 0 <= start < end <= 64
            assert end - start == int(row["Motif_Length"])
            assert seq[start:end] == str(row["Inserted_Motif"])
            expected_mask = "0" * start + "1" * (end - start) + "0" * (64 - end)
            assert mask == expected_mask
            expected_mut = hamming_distance(str(row["Original_Motif"]), str(row["Inserted_Motif"]))
            assert int(row["Mutation_Count"]) == expected_mut
            assert np.isclose(float(row["Actual_Mutation_Rate"]), expected_mut / int(row["Motif_Length"]), atol=1e-6)
        else:
            assert int(row["Motif_Start"]) == -1
            assert int(row["Motif_End"]) == -1
            assert int(row["Mutation_Count"]) == 0
            assert float(row["Actual_Mutation_Rate"]) == 0.0
            assert mask == "0" * 64


def test_controlled_mutation_variants_and_saving(tmp_path: Path) -> None:
    profiles = _make_mock_profiles()
    df = generate_synthetic_dataset(
        profiles=profiles,
        split_counts={"train": 30, "val": 15, "test": 15},
        seq_length=64,
        positive_ratio=0.8,
        seed=42,
    )
    test_df = df[df["Split"] == "test"]
    variants = generate_controlled_mutation_variants(
        test_df,
        mutation_rates=(0.0, 0.1, 0.2, 0.3),
        seed=99,
    )
    n_pos_test = int(test_df["Is_Positive"].sum())
    assert len(variants) == n_pos_test * 4

    for _, row in variants.iterrows():
        start, end = int(row["Motif_Start"]), int(row["Motif_End"])
        assert str(row["Sequence"])[start:end] == str(row["Inserted_Motif"])
        expected_muts = int(round(int(row["Motif_Length"]) * float(row["Mutation_Rate"])))
        assert hamming_distance(str(row["Original_Motif"]), str(row["Inserted_Motif"])) == expected_muts
        assert int(row["Mutation_Count"]) == expected_muts
        assert np.isclose(float(row["Actual_Mutation_Rate"]), expected_muts / int(row["Motif_Length"]), atol=1e-6)

    saved = save_synthetic_dataset(df, tmp_path, prefix="smoke")
    assert saved["csv"].exists()
    assert saved["fasta"].exists()
    assert saved["npz"].exists()
    assert len(read_fasta(saved["fasta"])) == len(df)
    npz_data = np.load(saved["npz"])
    assert npz_data["integer_sequences"].shape == (len(df), 64)
    assert npz_data["motif_masks"].shape == (len(df), 64)
