"""Synthetic DNA motif dataset generator backed by verified JASPAR PPM profiles.

Algorithm for positive sequences:
    1. Generate a random background DNA sequence of length ``L`` with target GC fraction.
    2. Sample a motif instance from a JASPAR Position Probability Matrix (PPM).
    3. Optionally apply point mutations at rate ``r`` (mutating ``round(W * r)`` distinct
       positions to a different canonical nucleotide).
    4. Implant the mutated motif at a uniformly random zero-based start position.
    5. Record ``[start, end)`` coordinates and the corresponding binary motif mask.

Negative sequences contain pure background DNA with no intentionally implanted motif
(``Motif_Start = -1``, ``Motif_End = -1``, all-zero ``Motif_Mask``). Note: random
background sequences may occasionally contain incidental motif-like subsequences by
chance; this is a known biological/statistical property of background DNA and is
documented in the dataset report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import (
    BACKGROUND_GC_CONTENT,
    MUTATION_RATES,
    POSITIVE_RATIO,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    SPLIT_COUNTS,
)
from src.dna_utils import (
    create_motif_mask,
    gc_content,
    hamming_distance,
    integer_encode,
    write_fasta,
)
from src.jaspar_loader import JasparMotifProfile, sample_motif_from_ppm

BASES = ("A", "C", "G", "T")
ALT_BASES = {
    "A": ("C", "G", "T"),
    "C": ("A", "G", "T"),
    "G": ("A", "C", "T"),
    "T": ("A", "C", "G"),
}

METADATA_COLUMNS = [
    "Sequence_ID",
    "Sequence",
    "Sequence_Length",
    "TF_Name",
    "JASPAR_ID",
    "Original_Motif",
    "Inserted_Motif",
    "Motif_Length",
    "Motif_Start",
    "Motif_End",
    "Mutation_Rate",
    "Mutation_Count",
    "Actual_Mutation_Rate",
    "GC_Content",
    "Is_Positive",
    "Motif_Mask",
    "Split",
    "Seed",
]


def generate_background_sequence(
    length: int,
    rng: np.random.Generator,
    gc_prob: float = BACKGROUND_GC_CONTENT,
) -> str:
    """Generate a random i.i.d. DNA background sequence with specified GC probability.

    Mathematical purpose:
        Samples each base independently from ``P(G) = P(C) = gc_prob / 2`` and
        ``P(A) = P(T) = (1 - gc_prob) / 2``.
    """
    if length < 1:
        raise ValueError(f"length must be >= 1, got {length}.")
    if not (0.0 <= gc_prob <= 1.0):
        raise ValueError(f"gc_prob must be in [0, 1], got {gc_prob}.")

    at_prob = (1.0 - gc_prob) / 2.0
    gc_half = gc_prob / 2.0
    probs = np.array([at_prob, gc_half, gc_half, at_prob], dtype=np.float64)
    indices = rng.choice(4, size=length, p=probs)
    return "".join(BASES[int(i)] for i in indices)


def mutate_motif(
    motif: str,
    mutation_rate: float,
    rng: np.random.Generator,
) -> str:
    """Apply controlled point mutations to a DNA motif sequence.

    Mathematical purpose:
        Selects ``k = int(round(len(motif) * mutation_rate))`` distinct positions
        uniformly without replacement and substitutes each selected base with one
        of the 3 other canonical nucleotides uniformly at random. Thus the Hamming
        distance between original and mutated motif equals ``k`` exactly.
    """
    if not (0.0 <= mutation_rate <= 1.0):
        raise ValueError(f"mutation_rate must be in [0, 1], got {mutation_rate}.")

    chars = list(motif.upper())
    num_mutations = int(round(len(chars) * mutation_rate))
    if num_mutations <= 0:
        return "".join(chars)

    positions = rng.choice(len(chars), size=min(num_mutations, len(chars)), replace=False)
    for pos in positions:
        orig_base = chars[int(pos)]
        alts = ALT_BASES[orig_base]
        chars[int(pos)] = alts[int(rng.integers(0, 3))]
    return "".join(chars)


def _allocate_counts(total: int, n_groups: int) -> list[int]:
    """Split ``total`` items as evenly as possible across ``n_groups`` buckets."""
    base, rem = divmod(total, n_groups)
    return [base + (1 if i < rem else 0) for i in range(n_groups)]


def generate_synthetic_dataset(
    profiles: Sequence[JasparMotifProfile],
    split_counts: dict[str, int] | None = None,
    seq_length: int = SEQUENCE_LENGTH,
    positive_ratio: float = POSITIVE_RATIO,
    gc_prob: float = BACKGROUND_GC_CONTENT,
    mutation_rates: Sequence[float] = MUTATION_RATES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a stratified, leakage-free synthetic DNA motif dataset.

    Stratification guarantees:
        - Each split (train/val/test) maintains the target positive/negative ratio.
        - Positive samples within each split are evenly balanced across all motif
          families (JASPAR profiles) and mutation rates.
        - Every generated sequence is globally unique across all splits, preventing
          duplicate records or cross-split data leakage.

    Returns:
        ``pd.DataFrame`` with columns defined in ``METADATA_COLUMNS``.
    """
    if not profiles:
        raise ValueError("At least one JasparMotifProfile is required.")
    if not (0.0 <= positive_ratio <= 1.0):
        raise ValueError(f"positive_ratio must be in [0, 1], got {positive_ratio}.")

    counts = dict(SPLIT_COUNTS if split_counts is None else split_counts)
    rates = list(mutation_rates)
    if not rates:
        raise ValueError("mutation_rates must contain at least one rate.")

    for prof in profiles:
        if prof.motif_length > seq_length:
            raise ValueError(
                f"Motif {prof.jaspar_id} length ({prof.motif_length}) exceeds "
                f"seq_length ({seq_length})."
            )

    rng = np.random.default_rng(seed)
    seen_sequences: set[str] = set()
    records: list[dict[str, object]] = []
    global_idx = 0

    for split_name, split_total in counts.items():
        n_pos = int(round(split_total * positive_ratio))
        n_neg = split_total - n_pos

        split_records: list[dict[str, object]] = []

        # Positive samples: stratified across profiles and mutation rates
        pos_per_profile = _allocate_counts(n_pos, len(profiles))
        for prof, prof_pos_count in zip(profiles, pos_per_profile):
            per_rate_counts = _allocate_counts(prof_pos_count, len(rates))
            for rate, rate_count in zip(rates, per_rate_counts):
                for _ in range(rate_count):
                    while True:
                        bg = generate_background_sequence(seq_length, rng, gc_prob=gc_prob)
                        orig_motif = sample_motif_from_ppm(prof.ppm, rng)
                        inserted_motif = mutate_motif(orig_motif, rate, rng)
                        start = int(rng.integers(0, seq_length - prof.motif_length + 1))
                        end = start + prof.motif_length
                        seq = bg[:start] + inserted_motif + bg[end:]
                        if seq not in seen_sequences:
                            seen_sequences.add(seq)
                            break

                    mask = create_motif_mask(seq_length, start, end)
                    mask_str = "".join(str(int(v)) for v in mask)
                    mut_count = hamming_distance(orig_motif, inserted_motif)
                    actual_mut_rate = round(mut_count / prof.motif_length, 6)
                    split_records.append(
                        {
                            "Sequence_ID": "",
                            "Sequence": seq,
                            "Sequence_Length": seq_length,
                            "TF_Name": prof.tf_name,
                            "JASPAR_ID": prof.jaspar_id,
                            "Original_Motif": orig_motif,
                            "Inserted_Motif": inserted_motif,
                            "Motif_Length": prof.motif_length,
                            "Motif_Start": start,
                            "Motif_End": end,
                            "Mutation_Rate": float(rate),
                            "Mutation_Count": mut_count,
                            "Actual_Mutation_Rate": actual_mut_rate,
                            "GC_Content": round(gc_content(seq), 6),
                            "Is_Positive": True,
                            "Motif_Mask": mask_str,
                            "Split": split_name,
                            "Seed": seed,
                        }
                    )

        # Negative samples: pure background DNA, no implanted motif
        for _ in range(n_neg):
            while True:
                seq = generate_background_sequence(seq_length, rng, gc_prob=gc_prob)
                if seq not in seen_sequences:
                    seen_sequences.add(seq)
                    break

            mask = create_motif_mask(seq_length, -1, -1)
            mask_str = "".join(str(int(v)) for v in mask)
            split_records.append(
                {
                    "Sequence_ID": "",
                    "Sequence": seq,
                    "Sequence_Length": seq_length,
                    "TF_Name": "NONE",
                    "JASPAR_ID": "NONE",
                    "Original_Motif": "",
                    "Inserted_Motif": "",
                    "Motif_Length": 0,
                    "Motif_Start": -1,
                    "Motif_End": -1,
                    "Mutation_Rate": 0.0,
                    "Mutation_Count": 0,
                    "Actual_Mutation_Rate": 0.0,
                    "GC_Content": round(gc_content(seq), 6),
                    "Is_Positive": False,
                    "Motif_Mask": mask_str,
                    "Split": split_name,
                    "Seed": seed,
                }
            )

        # Deterministically shuffle within each split before assigning IDs
        order = rng.permutation(len(split_records))
        for pos_in_split in order:
            rec = split_records[int(pos_in_split)]
            global_idx += 1
            rec["Sequence_ID"] = f"SYN_{split_name.upper()}_{global_idx:05d}"
            records.append(rec)

    return pd.DataFrame(records, columns=METADATA_COLUMNS)


def generate_controlled_mutation_variants(
    test_df: pd.DataFrame,
    mutation_rates: Sequence[float] = MUTATION_RATES,
    seed: int = RANDOM_SEED + 1000,
) -> pd.DataFrame:
    """Create controlled mutation-rate variants of positive test examples.

    Scientific purpose:
        Enables paired ablation experiments across mutation rates (e.g., 0%, 10%,
        20%, 30%) where every positive test sequence keeps its exact same flanking
        background DNA, motif coordinates, and original sampled motif while only
        varying the point-mutation rate. Because this operates strictly on the
        held-out test split, it introduces zero leakage into training or validation.

    Returns:
        ``pd.DataFrame`` with ``Base_Sequence_ID`` plus all ``METADATA_COLUMNS``.
    """
    pos_df = test_df[test_df["Is_Positive"] == True].copy()  # noqa: E712
    rng = np.random.default_rng(seed)
    variant_rows: list[dict[str, object]] = []

    for _, row in pos_df.iterrows():
        base_seq = str(row["Sequence"])
        orig_motif = str(row["Original_Motif"])
        start = int(row["Motif_Start"])
        end = int(row["Motif_End"])
        seq_len = int(row["Sequence_Length"])
        flank_left = base_seq[:start]
        flank_right = base_seq[end:]

        for rate in mutation_rates:
            mutated = mutate_motif(orig_motif, float(rate), rng)
            new_seq = flank_left + mutated + flank_right
            rate_tag = int(round(float(rate) * 100))
            mlen = int(row["Motif_Length"])
            mut_count = hamming_distance(orig_motif, mutated)
            actual_mut_rate = round(mut_count / mlen, 6) if mlen > 0 else 0.0
            variant_rows.append(
                {
                    "Base_Sequence_ID": str(row["Sequence_ID"]),
                    "Sequence_ID": f"{row['Sequence_ID']}_MUT{rate_tag:02d}",
                    "Sequence": new_seq,
                    "Sequence_Length": seq_len,
                    "TF_Name": str(row["TF_Name"]),
                    "JASPAR_ID": str(row["JASPAR_ID"]),
                    "Original_Motif": orig_motif,
                    "Inserted_Motif": mutated,
                    "Motif_Length": mlen,
                    "Motif_Start": start,
                    "Motif_End": end,
                    "Mutation_Rate": float(rate),
                    "Mutation_Count": mut_count,
                    "Actual_Mutation_Rate": actual_mut_rate,
                    "GC_Content": round(gc_content(new_seq), 6),
                    "Is_Positive": True,
                    "Motif_Mask": str(row["Motif_Mask"]),
                    "Split": str(row["Split"]),
                    "Seed": seed,
                }
            )

    cols = ["Base_Sequence_ID"] + METADATA_COLUMNS
    return pd.DataFrame(variant_rows, columns=cols)


def save_synthetic_dataset(
    df: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "synthetic_dataset",
    save_splits: bool = True,
    save_npz: bool = True,
) -> dict[str, Path]:
    """Save synthetic dataset to CSV, FASTA, and optionally NPZ + split CSV files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    csv_path = out_dir / f"{prefix}.csv"
    df.to_csv(csv_path, index=False)
    saved["csv"] = csv_path

    fasta_path = out_dir / f"{prefix}.fasta"
    fasta_records = [
        (
            f"{row['Sequence_ID']}|{row['Split']}|{row['TF_Name']}|pos={int(bool(row['Is_Positive']))}",
            str(row["Sequence"]),
        )
        for _, row in df.iterrows()
    ]
    write_fasta(fasta_records, fasta_path)
    saved["fasta"] = fasta_path

    if save_splits and "Split" in df.columns:
        for split_name, split_df in df.groupby("Split", sort=False):
            split_csv = out_dir / f"{prefix}_{split_name}.csv"
            split_df.to_csv(split_csv, index=False)
            saved[f"csv_{split_name}"] = split_csv

    if save_npz:
        npz_path = out_dir / f"{prefix}.npz"
        int_seqs = np.stack([integer_encode(s) for s in df["Sequence"]], axis=0)
        masks = np.stack(
            [np.fromiter((int(ch) for ch in m), dtype=np.int8, count=len(m)) for m in df["Motif_Mask"]],
            axis=0,
        )
        np.savez_compressed(
            npz_path,
            sequence_ids=df["Sequence_ID"].to_numpy(dtype=str),
            integer_sequences=int_seqs,
            motif_masks=masks,
            is_positive=df["Is_Positive"].to_numpy(dtype=bool),
            motif_starts=df["Motif_Start"].to_numpy(dtype=np.int32),
            motif_ends=df["Motif_End"].to_numpy(dtype=np.int32),
            tf_names=df["TF_Name"].to_numpy(dtype=str),
            splits=df["Split"].to_numpy(dtype=str),
        )
        saved["npz"] = npz_path

    return saved
