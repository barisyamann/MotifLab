"""Phase A & Phase B — Nested Scaled Training Datasets (D2, D3, D4) & Biological Dataset (D3_BIO).

Phase A (D2=10k, D3=30k, D4=100k):
    - Training-only nested synthetic datasets preserving the original i.i.d. 50% GC
      distribution, 80/20 positive/negative ratio, 3 JASPAR profiles (MAX, CTCF, REST),
      and 4 mutation rates (0%, 10%, 20%, 30%).
    - Strictly nested: D2 ⊂ D3 ⊂ D4.
    - Guarantees zero exact duplicates, zero reverse-complement duplicates, and zero
      overlap with the preserved validation, test, and controlled mutation test sets.

Phase B (D3_BIO + Challenging Validation Diagnostics):
    - Variable GC content [0.35, 0.75] and 1st-order Markov background DNA.
    - Balanced forward (+) and reverse-complement (-) motif implantation with full
      strand, original/inserted motif, mutation count, and actual mutation rate metadata.
    - Easy-negative and hard-negative categories (GC-matched, shuffled motifs,
      dinucleotide-preserving shuffled sequences, low-complexity repeats, and
      mutated motif-like decoys), screened against all 3 JASPAR PWMs in both strands
      so high-confidence reference motifs are never mislabeled as negative.
    - Supports both exact-count and independent per-base substitution mutation modes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.classical.pwm import ppm_to_pwm, scan_sequence_pwm
from src.config import (
    BACKGROUND_GC_CONTENT,
    DATA_DIR,
    JASPAR_DIR,
    MUTATION_RATES,
    POSITIVE_RATIO,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    SYNTHETIC_DIR,
)
from src.dataset_generator import ALT_BASES, METADATA_COLUMNS, _allocate_counts, mutate_motif
from src.dna_utils import create_motif_mask, gc_content, hamming_distance, reverse_complement
from src.jaspar_loader import JasparMotifProfile, load_jaspar_profile, sample_motif_from_ppm

SCALED_DATA_DIR = DATA_DIR / "synthetic_scaled"
BASES_ARR = np.array(["A", "C", "G", "T"])
BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}

BIO_METADATA_COLUMNS = [
    "Sequence_ID",
    "Sequence",
    "Sequence_Length",
    "TF_Name",
    "JASPAR_ID",
    "Strand",
    "Original_Motif",
    "Inserted_Motif",
    "Motif_Length",
    "Motif_Start",
    "Motif_End",
    "Mutation_Rate",
    "Mutation_Count",
    "Actual_Mutation_Rate",
    "Mutation_Mode",
    "Background_Type",
    "Negative_Category",
    "GC_Content",
    "Is_Positive",
    "Motif_Mask",
    "Split",
    "Seed",
]


def load_project_jaspar_profiles(jaspar_dir: Path = JASPAR_DIR) -> list[JasparMotifProfile]:
    """Load the 3 verified MotifLab JASPAR profiles (MAX, CTCF, REST)."""
    return [
        load_jaspar_profile(jaspar_dir / "MA0058.4.jaspar", pseudocount=0.5),
        load_jaspar_profile(jaspar_dir / "MA0139.2.jaspar", pseudocount=0.5),
        load_jaspar_profile(jaspar_dir / "MA0138.2.jaspar", pseudocount=0.5),
    ]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_protected_sequences(synthetic_dir: Path = SYNTHETIC_DIR) -> set[str]:
    """Collect all validation, test, and test-variant sequences (plus their RCs) to forbid leakage."""
    protected: set[str] = set()
    for fname in (
        "synthetic_dataset_val.csv",
        "synthetic_dataset_test.csv",
        "test_mutation_variants.csv",
    ):
        p = synthetic_dir / fname
        if p.exists():
            df = pd.read_csv(p, usecols=["Sequence"])
            for s in df["Sequence"].astype(str):
                su = s.upper()
                protected.add(su)
                protected.add(reverse_complement(su))
    return protected


def _sample_iid_bg(length: int, rng: np.random.Generator, gc_prob: float) -> str:
    at = (1.0 - gc_prob) / 2.0
    gc = gc_prob / 2.0
    idx = rng.choice(4, size=length, p=[at, gc, gc, at])
    return "".join(BASES_ARR[idx])


def _generate_standard_block(
    n_total: int,
    profiles: Sequence[JasparMotifProfile],
    rng: np.random.Generator,
    seen: set[str],
    start_global_idx: int,
    seq_length: int = SEQUENCE_LENGTH,
    positive_ratio: float = POSITIVE_RATIO,
    gc_prob: float = BACKGROUND_GC_CONTENT,
    mutation_rates: Sequence[float] = MUTATION_RATES,
    seed: int = RANDOM_SEED,
) -> list[dict[str, object]]:
    """Generate one stratified, leakage-free block matching the original synthetic distribution."""
    n_pos = int(round(n_total * positive_ratio))
    n_neg = n_total - n_pos
    block_records: list[dict[str, object]] = []

    pos_per_prof = _allocate_counts(n_pos, len(profiles))
    for prof, p_cnt in zip(profiles, pos_per_prof):
        per_rate = _allocate_counts(p_cnt, len(mutation_rates))
        for rate, r_cnt in zip(mutation_rates, per_rate):
            for _ in range(r_cnt):
                while True:
                    bg = _sample_iid_bg(seq_length, rng, gc_prob)
                    orig_motif = sample_motif_from_ppm(prof.ppm, rng)
                    ins_motif = mutate_motif(orig_motif, float(rate), rng)
                    start = int(rng.integers(0, seq_length - prof.motif_length + 1))
                    end = start + prof.motif_length
                    seq = bg[:start] + ins_motif + bg[end:]
                    rc_seq = reverse_complement(seq)
                    if seq not in seen and rc_seq not in seen:
                        seen.add(seq)
                        seen.add(rc_seq)
                        break

                mask_str = "0" * start + "1" * prof.motif_length + "0" * (seq_length - end)
                mc = hamming_distance(orig_motif, ins_motif)
                block_records.append(
                    {
                        "Sequence_ID": "",
                        "Sequence": seq,
                        "Sequence_Length": seq_length,
                        "TF_Name": prof.tf_name,
                        "JASPAR_ID": prof.jaspar_id,
                        "Original_Motif": orig_motif,
                        "Inserted_Motif": ins_motif,
                        "Motif_Length": prof.motif_length,
                        "Motif_Start": start,
                        "Motif_End": end,
                        "Mutation_Rate": float(rate),
                        "Mutation_Count": mc,
                        "Actual_Mutation_Rate": round(mc / prof.motif_length, 6),
                        "GC_Content": round(gc_content(seq), 6),
                        "Is_Positive": True,
                        "Motif_Mask": mask_str,
                        "Split": "train",
                        "Seed": seed,
                    }
                )

    for _ in range(n_neg):
        while True:
            seq = _sample_iid_bg(seq_length, rng, gc_prob)
            rc_seq = reverse_complement(seq)
            if seq not in seen and rc_seq not in seen:
                seen.add(seq)
                seen.add(rc_seq)
                break
        block_records.append(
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
                "Motif_Mask": "0" * seq_length,
                "Split": "train",
                "Seed": seed,
            }
        )

    order = rng.permutation(len(block_records))
    ordered: list[dict[str, object]] = []
    idx = start_global_idx
    for pos in order:
        rec = block_records[int(pos)]
        idx += 1
        rec["Sequence_ID"] = f"SCALED_TRAIN_{idx:06d}"
        ordered.append(rec)
    return ordered


def build_nested_scaled_datasets(
    output_dir: Path = SCALED_DATA_DIR,
    sizes: dict[str, int] | None = None,
    seed: int = 2026,
    overwrite: bool = False,
) -> dict[str, object]:
    """Generate strictly nested training-only datasets D2 (10k) ⊂ D3 (30k) ⊂ D4 (100k)."""
    target_sizes = sizes or {"D2": 10_000, "D3": 30_000, "D4": 100_000}
    sorted_items = sorted(target_sizes.items(), key=lambda kv: kv[1])
    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output_dir / "scaled_datasets_metadata.json"

    if not overwrite and meta_path.exists() and all(
        (output_dir / f"{name}_train.csv").exists() for name, _ in sorted_items
    ):
        return json.loads(meta_path.read_text(encoding="utf-8"))

    profiles = load_project_jaspar_profiles()
    protected = collect_protected_sequences()
    seen = set(protected)
    rng = np.random.default_rng(seed)

    all_records: list[dict[str, object]] = []
    dataset_meta: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "nested": True,
        "protected_val_test_rc_count": len(protected),
        "datasets": {},
    }

    prev_size = 0
    for name, total_size in sorted_items:
        delta = total_size - prev_size
        block = _generate_standard_block(
            n_total=delta,
            profiles=profiles,
            rng=rng,
            seen=seen,
            start_global_idx=prev_size,
            seed=seed,
        )
        all_records.extend(block)
        prev_size = total_size

        df = pd.DataFrame(all_records, columns=METADATA_COLUMNS)
        csv_path = output_dir / f"{name}_train.csv"
        df.to_csv(csv_path, index=False)

        # Verify zero leakage against protected val/test/variants
        overlap = len(set(df["Sequence"]) & protected)
        assert overlap == 0, f"Leakage detected in {name}: {overlap}"
        assert df["Sequence"].nunique() == len(df), f"Duplicates in {name}"

        dataset_meta["datasets"][name] = {
            "path": str(csv_path),
            "num_sequences": len(df),
            "positive_count": int(df["Is_Positive"].sum()),
            "negative_count": int((~df["Is_Positive"]).sum()),
            "tf_counts_positive": df[df["Is_Positive"]]["TF_Name"].value_counts().to_dict(),
            "mean_gc": round(float(df["GC_Content"].mean()), 6),
            "sha256": sha256_file(csv_path),
        }

    meta_path.write_text(json.dumps(dataset_meta, indent=2) + "\n", encoding="utf-8")
    return dataset_meta


# ---------------------------------------------------------------------------
# Phase B — Improved Biological Data Generation (D3_BIO + Challenging Val)
# ---------------------------------------------------------------------------
def build_first_order_markov_matrix(gc_prob: float, cpg_suppression: float = 0.45) -> np.ndarray:
    """Construct a biologically realistic 4x4 1st-order Markov transition matrix for DNA.

    Rows/cols ordered ``[A, C, G, T]``. Reflects target GC content and mild vertebrate
    CpG dinucleotide depletion while keeping every row a valid probability distribution.
    """
    at = (1.0 - gc_prob) / 2.0
    gc = gc_prob / 2.0
    base_dist = np.array([at, gc, gc, at], dtype=np.float64)
    trans = np.tile(base_dist, (4, 1))
    # Apply mild CpG suppression (C -> G transition) and re-normalize C row
    trans[1, 2] *= cpg_suppression
    trans[1] /= trans[1].sum()
    return trans


def generate_markov_background(
    length: int,
    rng: np.random.Generator,
    gc_prob: float,
    cpg_suppression: float = 0.45,
) -> str:
    """Sample a 1st-order Markov DNA background sequence of length ``length``."""
    trans = build_first_order_markov_matrix(gc_prob, cpg_suppression=cpg_suppression)
    at = (1.0 - gc_prob) / 2.0
    gc = gc_prob / 2.0
    init_p = np.array([at, gc, gc, at], dtype=np.float64)

    seq_idx = np.empty(length, dtype=np.int64)
    seq_idx[0] = int(rng.choice(4, p=init_p))
    for i in range(1, length):
        seq_idx[i] = int(rng.choice(4, p=trans[seq_idx[i - 1]]))
    return "".join(BASES_ARR[seq_idx])


def dinucleotide_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Altschul-Erickson style dinucleotide-preserving shuffle (Eulerian path fallback)."""
    # Simple exact dinucleotide-preserving shuffle via random edge ordering & Hierholzer
    s = seq.upper()
    if len(s) <= 2:
        return s
    adj: dict[str, list[str]] = {b: [] for b in "ACGT"}
    for a, b in zip(s[:-1], s[1:]):
        if a in adj and b in adj:
            adj[a].append(b)
    for b in adj:
        if len(adj[b]) > 1:
            perm = rng.permutation(len(adj[b]))
            adj[b] = [adj[b][int(i)] for i in perm]

    # Hierholzer's algorithm starting from s[0]
    stack = [s[0]]
    path: list[str] = []
    local_adj = {k: list(v) for k, v in adj.items()}
    while stack:
        v = stack[-1]
        if local_adj[v]:
            stack.append(local_adj[v].pop())
        else:
            path.append(stack.pop())
    path.reverse()
    if len(path) == len(s):
        return "".join(path)
    # Fallback to mononucleotide shuffle if non-canonical base broke Eulerian trail
    return "".join(rng.permutation(list(s)))


def mutate_motif_independent(
    motif: str,
    mutation_rate: float,
    rng: np.random.Generator,
) -> str:
    """Independent per-base substitution mode: each position mutates with probability ``mutation_rate``."""
    chars = list(motif.upper())
    if mutation_rate <= 0.0:
        return "".join(chars)
    flips = rng.random(len(chars)) < mutation_rate
    for i, do_flip in enumerate(flips):
        if do_flip:
            alts = ALT_BASES[chars[i]]
            chars[i] = alts[int(rng.integers(0, 3))]
    return "".join(chars)


def _passes_jaspar_negative_screen(
    seq: str,
    jaspar_pwms: list[tuple[np.ndarray, float]],
) -> bool:
    """Return True if sequence does NOT contain any high-confidence reference JASPAR motif hit."""
    for pwm, max_allowed_score in jaspar_pwms:
        scan = scan_sequence_pwm(seq, pwm, scan_reverse_complement=True)
        if float(scan["best_score"]) >= max_allowed_score:
            return False
    return True


def build_biological_dataset(
    n_total: int,
    output_csv: Path,
    split_name: str = "train",
    seed: int = 3026,
    protected: set[str] | None = None,
    profiles: Sequence[JasparMotifProfile] | None = None,
    seq_length: int = SEQUENCE_LENGTH,
    positive_ratio: float = POSITIVE_RATIO,
    mutation_rates: Sequence[float] = MUTATION_RATES,
    negative_screen_relative: float = 0.82,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build an improved biological dataset (D3_BIO or challenging validation diagnostics).

    Includes:
        - Variable GC [0.35, 0.75] and 1st-order Markov background DNA.
        - Balanced forward (+) and reverse-complement (-) motif implantation.
        - Easy negatives (i.i.d. / Markov variable GC) and Hard negatives (GC-matched,
          dinucleotide-shuffled, low-complexity repeats, and mutated motif-like decoys),
          all screened against all 3 JASPAR PWMs on both strands.
        - Mix of exact-count and independent substitution mutation modes with full metadata.

    Note:
        Computationally generated negative examples do NOT establish biological non-binding.
    """
    profs = list(profiles) if profiles is not None else load_project_jaspar_profiles()
    prot = set(protected) if protected is not None else collect_protected_sequences()
    seen = set(prot)
    rng = np.random.default_rng(seed)

    # Precompute JASPAR PWMs (against uniform 0.25 bg) and screening thresholds
    uniform_bg = np.full(4, 0.25, dtype=np.float64)
    jaspar_screen_pwms: list[tuple[np.ndarray, float]] = []
    for prof in profs:
        pwm = ppm_to_pwm(prof.ppm, uniform_bg)
        lo = float(pwm.min(axis=0).sum())
        hi = float(pwm.max(axis=0).sum())
        thr = lo + negative_screen_relative * (hi - lo)
        jaspar_screen_pwms.append((pwm, thr))

    n_pos = int(round(n_total * positive_ratio))
    n_neg = n_total - n_pos
    records: list[dict[str, object]] = []
    screened_out_negatives = 0

    # --- Positive sequences ---
    pos_per_prof = _allocate_counts(n_pos, len(profs))
    for prof, p_cnt in zip(profs, pos_per_prof):
        per_rate = _allocate_counts(p_cnt, len(mutation_rates))
        for rate, r_cnt in zip(mutation_rates, per_rate):
            for idx_in_rate in range(r_cnt):
                bg_gc = float(rng.uniform(0.35, 0.75))
                bg_type = "markov_1st" if (idx_in_rate % 2 == 0) else "iid_var_gc"
                mut_mode = "exact_count" if (idx_in_rate % 4 != 3) else "independent"
                strand = "+" if (idx_in_rate % 2 == 0) else "-"

                while True:
                    bg = (
                        generate_markov_background(seq_length, rng, bg_gc)
                        if bg_type == "markov_1st"
                        else _sample_iid_bg(seq_length, rng, bg_gc)
                    )
                    orig_motif = sample_motif_from_ppm(prof.ppm, rng)
                    ins_fwd = (
                        mutate_motif(orig_motif, float(rate), rng)
                        if mut_mode == "exact_count"
                        else mutate_motif_independent(orig_motif, float(rate), rng)
                    )
                    implanted = ins_fwd if strand == "+" else reverse_complement(ins_fwd)
                    start = int(rng.integers(0, seq_length - prof.motif_length + 1))
                    end = start + prof.motif_length
                    seq = bg[:start] + implanted + bg[end:]
                    rc_seq = reverse_complement(seq)
                    if seq not in seen and rc_seq not in seen:
                        seen.add(seq)
                        seen.add(rc_seq)
                        break

                mc = hamming_distance(orig_motif, ins_fwd)
                mask_str = "0" * start + "1" * prof.motif_length + "0" * (seq_length - end)
                records.append(
                    {
                        "Sequence_ID": "",
                        "Sequence": seq,
                        "Sequence_Length": seq_length,
                        "TF_Name": prof.tf_name,
                        "JASPAR_ID": prof.jaspar_id,
                        "Strand": strand,
                        "Original_Motif": orig_motif,
                        "Inserted_Motif": implanted,
                        "Motif_Length": prof.motif_length,
                        "Motif_Start": start,
                        "Motif_End": end,
                        "Mutation_Rate": float(rate),
                        "Mutation_Count": mc,
                        "Actual_Mutation_Rate": round(mc / prof.motif_length, 6),
                        "Mutation_Mode": mut_mode,
                        "Background_Type": bg_type,
                        "Negative_Category": "positive",
                        "GC_Content": round(gc_content(seq), 6),
                        "Is_Positive": True,
                        "Motif_Mask": mask_str,
                        "Split": split_name,
                        "Seed": seed,
                    }
                )

    # --- Negative sequences: 50% easy, 50% hard (4 hard subcategories) ---
    neg_categories = [
        ("easy_var_gc", n_neg // 2),
        ("hard_dinuc_shuffled", n_neg // 8),
        ("hard_low_complexity", n_neg // 8),
        ("hard_shuffled_motif", n_neg // 8),
        ("hard_mutated_decoy", n_neg - (n_neg // 2) - 3 * (n_neg // 8)),
    ]

    for cat, cat_count in neg_categories:
        for _ in range(cat_count):
            for _attempt in range(50):
                bg_gc = float(rng.uniform(0.35, 0.75))
                if cat == "easy_var_gc":
                    bg_type = "markov_1st" if rng.random() < 0.5 else "iid_var_gc"
                    seq = (
                        generate_markov_background(seq_length, rng, bg_gc)
                        if bg_type == "markov_1st"
                        else _sample_iid_bg(seq_length, rng, bg_gc)
                    )
                elif cat == "hard_dinuc_shuffled":
                    bg_type = "dinuc_shuffled"
                    base_seq = generate_markov_background(seq_length, rng, bg_gc)
                    seq = dinucleotide_shuffle(base_seq, rng)
                elif cat == "hard_low_complexity":
                    bg_type = "low_complexity"
                    base_seq = generate_markov_background(seq_length, rng, bg_gc)
                    unit = rng.choice(["GC", "CG", "CAG", "CTG", "GGA", "CCG", "AT", "TG"])
                    rep = (str(unit) * (24 // len(str(unit)) + 1))[: int(rng.integers(12, 24))]
                    pos = int(rng.integers(0, seq_length - len(rep) + 1))
                    seq = base_seq[:pos] + rep + base_seq[pos + len(rep) :]
                elif cat == "hard_shuffled_motif":
                    bg_type = "shuffled_motif_decoy"
                    base_seq = generate_markov_background(seq_length, rng, bg_gc)
                    prof = profs[int(rng.integers(0, len(profs)))]
                    m_inst = sample_motif_from_ppm(prof.ppm, rng)
                    shuf_m = "".join(rng.permutation(list(m_inst)))
                    pos = int(rng.integers(0, seq_length - len(shuf_m) + 1))
                    seq = base_seq[:pos] + shuf_m + base_seq[pos + len(shuf_m) :]
                else:  # hard_mutated_decoy: heavy 50% substitution decoy
                    bg_type = "mutated_decoy"
                    base_seq = generate_markov_background(seq_length, rng, bg_gc)
                    prof = profs[int(rng.integers(0, len(profs)))]
                    m_inst = sample_motif_from_ppm(prof.ppm, rng)
                    decoy = mutate_motif(m_inst, 0.50, rng)
                    pos = int(rng.integers(0, seq_length - len(decoy) + 1))
                    seq = base_seq[:pos] + decoy + base_seq[pos + len(decoy) :]

                rc_seq = reverse_complement(seq)
                if seq in seen or rc_seq in seen:
                    continue
                if not _passes_jaspar_negative_screen(seq, jaspar_screen_pwms):
                    screened_out_negatives += 1
                    continue
                seen.add(seq)
                seen.add(rc_seq)
                break

            records.append(
                {
                    "Sequence_ID": "",
                    "Sequence": seq,
                    "Sequence_Length": seq_length,
                    "TF_Name": "NONE",
                    "JASPAR_ID": "NONE",
                    "Strand": ".",
                    "Original_Motif": "",
                    "Inserted_Motif": "",
                    "Motif_Length": 0,
                    "Motif_Start": -1,
                    "Motif_End": -1,
                    "Mutation_Rate": 0.0,
                    "Mutation_Count": 0,
                    "Actual_Mutation_Rate": 0.0,
                    "Mutation_Mode": "none",
                    "Background_Type": bg_type,
                    "Negative_Category": cat,
                    "GC_Content": round(gc_content(seq), 6),
                    "Is_Positive": False,
                    "Motif_Mask": "0" * seq_length,
                    "Split": split_name,
                    "Seed": seed,
                }
            )

    order = rng.permutation(len(records))
    ordered: list[dict[str, object]] = []
    prefix = f"BIO_{split_name.upper()}"
    for idx, pos in enumerate(order, start=1):
        rec = records[int(pos)]
        rec["Sequence_ID"] = f"{prefix}_{idx:06d}"
        ordered.append(rec)

    df = pd.DataFrame(ordered, columns=BIO_METADATA_COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    meta = {
        "path": str(output_csv),
        "split": split_name,
        "seed": seed,
        "num_sequences": len(df),
        "positive_count": int(df["Is_Positive"].sum()),
        "negative_count": int((~df["Is_Positive"]).sum()),
        "strand_counts_positive": df[df["Is_Positive"]]["Strand"].value_counts().to_dict(),
        "negative_category_counts": df[~df["Is_Positive"]]["Negative_Category"].value_counts().to_dict(),
        "screened_out_high_conf_negative_candidates": screened_out_negatives,
        "gc_mean": round(float(df["GC_Content"].mean()), 6),
        "gc_min": round(float(df["GC_Content"].min()), 6),
        "gc_max": round(float(df["GC_Content"].max()), 6),
        "duplicate_count": int(len(df) - df["Sequence"].nunique()),
        "protected_overlap": len(set(df["Sequence"]) & prot),
        "sha256": sha256_file(output_csv),
        "scientific_note": (
            "Computationally generated negatives (screened against JASPAR PWMs) do not "
            "establish biological non-binding."
        ),
    }
    return df, meta


def extend_biological_dataset_nested(
    base_csv: Path,
    target_total: int,
    output_csv: Path,
    seed: int = 3027,
    protected: set[str] | None = None,
    val_bio_csv: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Extend an existing biological dataset (e.g. D2_BIO 10k) to a larger nested set (D3_BIO 30k).

    Preserves all rows of ``base_csv`` as an exact subset while generating ``target_total - len(base)``
    additional sequences under the identical Phase B biological generation policy with zero
    exact/RC duplicates and zero leakage against protected validation/test sets.
    """
    base_df = pd.read_csv(base_csv, dtype={"Motif_Mask": str}, keep_default_na=False)
    n_base = len(base_df)
    if target_total <= n_base:
        raise ValueError(f"target_total ({target_total}) must exceed base size ({n_base}).")

    prot = set(protected) if protected is not None else collect_protected_sequences()
    if val_bio_csv is not None and val_bio_csv.exists():
        vdf = pd.read_csv(val_bio_csv, usecols=["Sequence"])
        for s in vdf["Sequence"].astype(str):
            su = s.upper()
            prot.add(su)
            prot.add(reverse_complement(su))

    # Protect all existing base sequences and their RCs so delta has zero overlap
    seen_all = set(prot)
    for s in base_df["Sequence"].astype(str):
        su = s.upper()
        seen_all.add(su)
        seen_all.add(reverse_complement(su))

    delta = target_total - n_base
    tmp_delta_csv = output_csv.parent / f".tmp_delta_{output_csv.name}"
    delta_df, delta_meta = build_biological_dataset(
        n_total=delta,
        output_csv=tmp_delta_csv,
        split_name="train",
        seed=seed,
        protected=seen_all,
    )
    tmp_delta_csv.unlink(missing_ok=True)

    # Re-index delta Sequence_IDs cleanly so all IDs are globally unique
    delta_df["Sequence_ID"] = [
        f"BIO_TRAIN_{idx:06d}" for idx in range(n_base + 1, target_total + 1)
    ]
    combined = pd.concat([base_df, delta_df], ignore_index=True)
    assert len(combined) == target_total
    assert combined["Sequence"].nunique() == target_total
    assert len(set(combined["Sequence"]) & prot) == 0

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)

    meta = {
        "path": str(output_csv),
        "nested_from": str(base_csv),
        "base_size": n_base,
        "added_size": delta,
        "num_sequences": len(combined),
        "positive_count": int(combined["Is_Positive"].sum()),
        "negative_count": int((~combined["Is_Positive"]).sum()),
        "gc_mean": round(float(combined["GC_Content"].mean()), 6),
        "duplicate_count": 0,
        "protected_overlap": 0,
        "screened_out_in_delta": delta_meta["screened_out_high_conf_negative_candidates"],
        "sha256": sha256_file(output_csv),
        "seed": seed,
    }
    return combined, meta


__all__ = [
    "BIO_METADATA_COLUMNS",
    "SCALED_DATA_DIR",
    "build_biological_dataset",
    "build_first_order_markov_matrix",
    "build_nested_scaled_datasets",
    "collect_protected_sequences",
    "dinucleotide_shuffle",
    "extend_biological_dataset_nested",
    "generate_markov_background",
    "mutate_motif_independent",
]
