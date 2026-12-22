"""Dataset validation and basic exploratory plotting script for MotifLab (Stage 2).

Performs all integrity, stratification, duplicate, leakage, coordinate, mask, and
provenance checks across the JASPAR, synthetic, and ENCODE datasets, writes a JSON
validation report, and generates the five required PNG figures under
``results/dataset_analysis/``.

Usage:
    python scripts/data/validate_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATASET_ANALYSIS_DIR,
    DEFAULT_PSEUDOCOUNT,
    ENCODE_DIR,
    JASPAR_DIR,
    SEQUENCE_LENGTH,
    SYNTHETIC_DIR,
)
from src.dna_utils import gc_content, hamming_distance, read_fasta, validate_sequence  # noqa: E402
from src.jaspar_loader import load_jaspar_profile  # noqa: E402


def validate_synthetic(syn_dir: Path) -> tuple[pd.DataFrame, dict[str, object], list[str]]:
    """Run all validation checks on the synthetic dataset."""
    errors: list[str] = []
    csv_path = syn_dir / "synthetic_dataset.csv"
    fasta_path = syn_dir / "synthetic_dataset.fasta"
    npz_path = syn_dir / "synthetic_dataset.npz"
    variants_path = syn_dir / "test_mutation_variants.csv"

    df = pd.read_csv(csv_path, dtype={"Motif_Mask": str}, keep_default_na=False)
    fasta_records = read_fasta(fasta_path)
    if len(fasta_records) != len(df):
        errors.append(f"FASTA count ({len(fasta_records)}) != CSV count ({len(df)}).")

    # Lengths & valid characters
    invalid_lengths = int((df["Sequence"].str.len() != SEQUENCE_LENGTH).sum())
    invalid_chars = int(sum(not validate_sequence(s, allow_n=False) for s in df["Sequence"]))
    if invalid_lengths > 0:
        errors.append(f"Found {invalid_lengths} synthetic sequences with length != {SEQUENCE_LENGTH}.")
    if invalid_chars > 0:
        errors.append(f"Found {invalid_chars} synthetic sequences with invalid DNA characters.")

    # Split counts & pos/neg ratios
    split_counts = df["Split"].value_counts().to_dict()
    pos_count = int(df["Is_Positive"].sum())
    neg_count = int((~df["Is_Positive"]).sum())
    pos_ratio = pos_count / len(df) if len(df) else 0.0

    per_split_pos_ratio = {
        split: round(float(sub["Is_Positive"].mean()), 4)
        for split, sub in df.groupby("Split")
    }

    # Motif family distribution (positives)
    pos_df = df[df["Is_Positive"] == True]  # noqa: E712
    tf_counts = pos_df["TF_Name"].value_counts().to_dict()
    tf_by_split = {
        split: sub["TF_Name"].value_counts().to_dict()
        for split, sub in pos_df.groupby("Split")
    }
    mutation_rate_counts = pos_df["Mutation_Rate"].value_counts().sort_index().to_dict()

    # Coordinate, slice, mask, and mutation distance checks
    bad_coords = 0
    bad_slices = 0
    bad_masks = 0
    bad_mut_dist = 0

    for _, row in df.iterrows():
        seq = str(row["Sequence"])
        mask = str(row["Motif_Mask"])
        if len(mask) != SEQUENCE_LENGTH:
            bad_masks += 1
            continue
        if bool(row["Is_Positive"]):
            start = int(row["Motif_Start"])
            end = int(row["Motif_End"])
            mlen = int(row["Motif_Length"])
            if not (0 <= start < end <= SEQUENCE_LENGTH and (end - start) == mlen):
                bad_coords += 1
            else:
                if seq[start:end] != str(row["Inserted_Motif"]):
                    bad_slices += 1
                expected_mask = "0" * start + "1" * mlen + "0" * (SEQUENCE_LENGTH - end)
                if mask != expected_mask:
                    bad_masks += 1
                expected_hd = int(round(mlen * float(row["Mutation_Rate"])))
                actual_hd = hamming_distance(str(row["Original_Motif"]), str(row["Inserted_Motif"]))
                if actual_hd != expected_hd:
                    bad_mut_dist += 1
        else:
            if int(row["Motif_Start"]) != -1 or int(row["Motif_End"]) != -1:
                bad_coords += 1
            if mask != "0" * SEQUENCE_LENGTH:
                bad_masks += 1

    if bad_coords:
        errors.append(f"Synthetic coordinate errors: {bad_coords}")
    if bad_slices:
        errors.append(f"Synthetic motif substring mismatches: {bad_slices}")
    if bad_masks:
        errors.append(f"Synthetic binary mask mismatches: {bad_masks}")
    if bad_mut_dist:
        errors.append(f"Synthetic mutation Hamming distance mismatches: {bad_mut_dist}")

    # NPZ verification
    npz_data = np.load(npz_path)
    if npz_data["integer_sequences"].shape != (len(df), SEQUENCE_LENGTH):
        errors.append(f"NPZ integer_sequences shape mismatch: {npz_data['integer_sequences'].shape}")
    if npz_data["motif_masks"].shape != (len(df), SEQUENCE_LENGTH):
        errors.append(f"NPZ motif_masks shape mismatch: {npz_data['motif_masks'].shape}")

    # Duplicate & cross-split leakage checks
    duplicate_count = int(len(df) - df["Sequence"].nunique())
    if duplicate_count > 0:
        errors.append(f"Found {duplicate_count} duplicate synthetic sequences.")

    split_sets = {
        split: set(sub["Sequence"]) for split, sub in df.groupby("Split")
    }
    leakage_pairs: dict[str, int] = {}
    split_names = sorted(split_sets.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = len(split_sets[s1] & split_sets[s2])
            leakage_pairs[f"{s1}_vs_{s2}"] = overlap
            if overlap > 0:
                errors.append(f"Data leakage between {s1} and {s2}: {overlap} shared sequences.")

    # Controlled test mutation variants leakage check
    variants_count = 0
    variants_leakage = 0
    if variants_path.exists():
        vdf = pd.read_csv(variants_path, dtype={"Motif_Mask": str}, keep_default_na=False)
        variants_count = len(vdf)
        train_val_seqs = split_sets.get("train", set()) | split_sets.get("val", set())
        variants_leakage = len(set(vdf["Sequence"]) & train_val_seqs)
        if variants_leakage > 0:
            errors.append(f"Test mutation variants leaked into train/val: {variants_leakage}")

    gc_vals = df["GC_Content"].astype(float)
    start_vals = pos_df["Motif_Start"].astype(int)

    summary = {
        "total_sequences": len(df),
        "split_counts": split_counts,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_ratio": round(pos_ratio, 4),
        "per_split_positive_ratio": per_split_pos_ratio,
        "tf_counts_positive": tf_counts,
        "tf_by_split_positive": tf_by_split,
        "mutation_rate_counts_positive": {str(k): int(v) for k, v in mutation_rate_counts.items()},
        "invalid_lengths": invalid_lengths,
        "invalid_characters": invalid_chars,
        "bad_coordinates": bad_coords,
        "bad_motif_slices": bad_slices,
        "bad_masks": bad_masks,
        "bad_mutation_distances": bad_mut_dist,
        "duplicate_sequences": duplicate_count,
        "cross_split_leakage": leakage_pairs,
        "controlled_test_variants_count": variants_count,
        "controlled_test_variants_leakage": variants_leakage,
        "gc_content_stats": {
            "mean": round(float(gc_vals.mean()), 4),
            "std": round(float(gc_vals.std()), 4),
            "min": round(float(gc_vals.min()), 4),
            "max": round(float(gc_vals.max()), 4),
        },
        "motif_start_stats": {
            "mean": round(float(start_vals.mean()), 2),
            "std": round(float(start_vals.std()), 2),
            "min": int(start_vals.min()),
            "max": int(start_vals.max()),
        },
    }
    return df, summary, errors


def validate_encode(enc_dir: Path) -> tuple[pd.DataFrame, dict[str, object], list[str]]:
    """Run all validation checks on the ENCODE biological dataset."""
    errors: list[str] = []
    csv_path = enc_dir / "encode_dataset.csv"
    fasta_path = enc_dir / "encode_dataset.fasta"
    meta_path = enc_dir / "encode_sources_metadata.json"

    df = pd.read_csv(csv_path, dtype={"Motif_Mask": str}, keep_default_na=False)
    fasta_records = read_fasta(fasta_path)
    if len(fasta_records) != len(df):
        errors.append(f"ENCODE FASTA count ({len(fasta_records)}) != CSV count ({len(df)}).")

    if not meta_path.exists():
        errors.append("Missing encode_sources_metadata.json.")
        meta = {}
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    # Ensure no fake ground-truth motif columns exist
    forbidden_cols = {"Motif_Start", "Motif_End", "Motif_Mask", "Inserted_Motif"}
    present_forbidden = forbidden_cols.intersection(set(df.columns))
    if present_forbidden:
        errors.append(f"ENCODE dataset must not contain fabricated motif label columns: {present_forbidden}")

    # Lengths, valid bases, N fraction, assembly
    invalid_lengths = int((df["Sequence"].str.len() != SEQUENCE_LENGTH).sum())
    invalid_chars = int(sum(not validate_sequence(s, allow_n=True) for s in df["Sequence"]))
    n_fractions = df["Sequence"].apply(lambda s: s.count("N") / len(s))
    max_n_frac = float(n_fractions.max()) if len(df) else 0.0
    assemblies = sorted(df["Genome_Assembly"].unique().tolist())

    if invalid_lengths > 0:
        errors.append(f"ENCODE invalid sequence lengths: {invalid_lengths}")
    if invalid_chars > 0:
        errors.append(f"ENCODE invalid DNA characters: {invalid_chars}")
    if assemblies != ["GRCh38"]:
        errors.append(f"Expected only GRCh38 assembly in ENCODE data, got {assemblies}")

    # Duplicate check
    duplicate_count = int(len(df) - df["Sequence"].nunique())
    if duplicate_count > 0:
        errors.append(f"Found {duplicate_count} duplicate ENCODE sequences.")

    # Within-TF genomic interval overlap check
    within_tf_overlaps = 0
    for _, sub in df.groupby(["TF_Name", "Chromosome"]):
        intervals = sorted(zip(sub["Genomic_Start"].astype(int), sub["Genomic_End"].astype(int)))
        for idx in range(1, len(intervals)):
            if intervals[idx][0] < intervals[idx - 1][1]:
                within_tf_overlaps += 1
    if within_tf_overlaps > 0:
        errors.append(f"Found {within_tf_overlaps} overlapping genomic intervals within a TF.")

    # Check raw peak files exist
    missing_raw = []
    for src in meta.get("sources", []):
        raw_file = enc_dir / src["raw_file"]
        if not raw_file.exists():
            missing_raw.append(str(raw_file))
    if missing_raw:
        errors.append(f"Missing ENCODE raw peak files: {missing_raw}")

    gc_vals = df["Sequence"].apply(gc_content)
    summary = {
        "total_sequences": len(df),
        "tf_counts": df["TF_Name"].value_counts().to_dict(),
        "assemblies": assemblies,
        "invalid_lengths": invalid_lengths,
        "invalid_characters": invalid_chars,
        "max_n_fraction": round(max_n_frac, 6),
        "duplicate_sequences": duplicate_count,
        "within_tf_genomic_overlaps": within_tf_overlaps,
        "gc_content_stats": {
            "mean": round(float(gc_vals.mean()), 4),
            "std": round(float(gc_vals.std()), 4),
            "min": round(float(gc_vals.min()), 4),
            "max": round(float(gc_vals.max()), 4),
        },
        "signal_value_stats": {
            "mean": round(float(df["Signal_Value"].astype(float).mean()), 2),
            "min": round(float(df["Signal_Value"].astype(float).min()), 2),
            "max": round(float(df["Signal_Value"].astype(float).max()), 2),
        },
    }
    return df, summary, errors


def validate_jaspar(jaspar_dir: Path) -> tuple[list, dict[str, object], list[str]]:
    """Verify JASPAR PFM files and provenance metadata."""
    errors: list[str] = []
    meta_path = jaspar_dir / "jaspar_profiles_metadata.json"
    if not meta_path.exists():
        return [], {}, ["Missing jaspar_profiles_metadata.json."]

    meta_list = json.loads(meta_path.read_text(encoding="utf-8"))
    profiles = []
    for entry in meta_list:
        pfm_file = jaspar_dir / entry["pfm_file"]
        if not pfm_file.exists():
            errors.append(f"Missing JASPAR PFM file: {pfm_file}")
            continue
        prof = load_jaspar_profile(
            pfm_path=pfm_file,
            organism=entry.get("organism", "Homo sapiens"),
            source_url=entry.get("source_url", ""),
            pfm_url=entry.get("pfm_url", ""),
            pseudocount=float(entry.get("pseudocount", DEFAULT_PSEUDOCOUNT)),
            retrieved_at=entry.get("retrieved_at", ""),
        )
        if not np.allclose(prof.ppm.sum(axis=0), np.ones(prof.motif_length)):
            errors.append(f"PPM columns do not sum to 1 for {prof.jaspar_id}.")
        profiles.append(prof)

    summary = {
        "profile_count": len(profiles),
        "profiles": [
            {
                "jaspar_id": p.jaspar_id,
                "tf_name": p.tf_name,
                "motif_length": p.motif_length,
                "consensus": p.consensus,
                "organism": p.organism,
                "source_url": p.source_url,
            }
            for p in profiles
        ],
    }
    return profiles, summary, errors


def generate_plots(
    syn_df: pd.DataFrame,
    enc_df: pd.DataFrame,
    profiles: list,
    out_dir: Path,
) -> list[Path]:
    """Generate ONLY the five requested PNG plots for Stage 2."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
    created: list[Path] = []

    tf_order = [p.tf_name for p in profiles]
    colors = ["#2563EB", "#059669", "#D97706"]

    # 1. Motif family distribution (Synthetic positive vs ENCODE)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    pos_syn = syn_df[syn_df["Is_Positive"] == True]  # noqa: E712
    syn_counts = [int((pos_syn["TF_Name"] == tf).sum()) for tf in tf_order]
    enc_counts = [int((enc_df["TF_Name"] == tf).sum()) for tf in tf_order]

    bars1 = axes[0].bar(tf_order, syn_counts, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_title("Synthetic Dataset (Positive Sequences)")
    axes[0].set_ylabel("Sequence Count")
    axes[0].set_xlabel("Transcription Factor")
    axes[0].set_ylim(0, max(syn_counts) * 1.18)
    for bar, count in zip(bars1, syn_counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, count + 12, str(count), ha="center", va="bottom")

    bars2 = axes[1].bar(tf_order, enc_counts, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_title("ENCODE ChIP-seq Dataset (GRCh38)")
    axes[1].set_ylabel("Sequence Count")
    axes[1].set_xlabel("Transcription Factor")
    axes[1].set_ylim(0, max(enc_counts) * 1.18)
    for bar, count in zip(bars2, enc_counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, count + 4, str(count), ha="center", va="bottom")

    fig.suptitle("Motif Family Distribution", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / "motif_family_distribution.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # 2. Positive / Negative sample distribution across splits
    splits = ["train", "val", "test"]
    pos_vals = [int(((syn_df["Split"] == s) & (syn_df["Is_Positive"] == True)).sum()) for s in splits]  # noqa: E712
    neg_vals = [int(((syn_df["Split"] == s) & (syn_df["Is_Positive"] == False)).sum()) for s in splits]  # noqa: E712
    x = np.arange(len(splits))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b_pos = ax.bar(x - width / 2, pos_vals, width, label="Positive (80%)", color="#2563EB", edgecolor="black", linewidth=0.6)
    b_neg = ax.bar(x + width / 2, neg_vals, width, label="Negative (20%)", color="#94A3B8", edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Train (2,100)", "Validation (450)", "Test (450)"])
    ax.set_ylabel("Sequence Count")
    ax.set_title("Positive vs. Negative Sample Distribution by Split", fontweight="bold")
    ax.set_ylim(0, max(pos_vals) * 1.18)
    ax.legend()
    for bars in (b_pos, b_neg):
        for bar in bars:
            h = int(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, h + 25, str(h), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    p2 = out_dir / "positive_negative_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # 3. GC content distribution (Synthetic vs ENCODE)
    syn_gc = syn_df["GC_Content"].astype(float)
    enc_gc = enc_df["Sequence"].apply(gc_content)
    bins = np.linspace(0.15, 0.85, 29)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(syn_gc, bins=bins, density=True, alpha=0.6, color="#2563EB", edgecolor="black", linewidth=0.4,
            label=f"Synthetic (mean={syn_gc.mean():.3f}, std={syn_gc.std():.3f})")
    ax.hist(enc_gc, bins=bins, density=True, alpha=0.55, color="#D97706", edgecolor="black", linewidth=0.4,
            label=f"ENCODE GRCh38 (mean={enc_gc.mean():.3f}, std={enc_gc.std():.3f})")
    ax.axvline(0.5, color="#334155", linestyle="--", linewidth=1.0, label="Target synthetic GC = 0.50")
    ax.set_xlabel("GC Content Fraction")
    ax.set_ylabel("Density")
    ax.set_title("GC Content Distribution (Synthetic vs. ENCODE)", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    p3 = out_dir / "gc_content_distribution.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    # 4. Motif start position histogram
    fig, ax = plt.subplots(figsize=(8, 4.5))
    starts = pos_syn["Motif_Start"].astype(int)
    ax.hist(starts, bins=np.arange(0, SEQUENCE_LENGTH + 4, 4), color="#059669", edgecolor="black", linewidth=0.5, alpha=0.8)
    ax.set_xlabel("Motif Start Position (0-based index in 128-bp sequence)")
    ax.set_ylabel("Frequency")
    ax.set_title("Motif Start Position Histogram (Synthetic Positive Sequences)", fontweight="bold")
    ax.set_xlim(0, SEQUENCE_LENGTH)
    fig.tight_layout()
    p4 = out_dir / "motif_start_position_histogram.png"
    fig.savefig(p4)
    plt.close(fig)
    created.append(p4)

    # 5. Three JASPAR motif PPM heatmaps
    fig, axes = plt.subplots(len(profiles), 1, figsize=(11, 7.5))
    if len(profiles) == 1:
        axes = [axes]
    bases = ["A", "C", "G", "T"]
    for ax, prof in zip(axes, profiles):
        im = ax.imshow(prof.ppm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_yticks(range(4))
        ax.set_yticklabels(bases)
        ax.set_xticks(range(prof.motif_length))
        ax.set_xticklabels([f"{i + 1}\n{ch}" for i, ch in enumerate(prof.consensus)], fontsize=8)
        ax.set_title(
            f"{prof.tf_name} ({prof.jaspar_id}) — Length: {prof.motif_length} bp — Consensus: {prof.consensus}",
            fontweight="bold",
            fontsize=10,
        )
        for r in range(4):
            for c in range(prof.motif_length):
                val = prof.ppm[r, c]
                txt_color = "white" if val >= 0.55 else "black"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label="P(base)")

    fig.suptitle("JASPAR Position Probability Matrix (PPM) Heatmaps", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p5 = out_dir / "jaspar_ppm_heatmaps.png"
    fig.savefig(p5)
    plt.close(fig)
    created.append(p5)

    return created


def main() -> None:
    profiles, jaspar_summary, jaspar_errors = validate_jaspar(JASPAR_DIR)
    syn_df, syn_summary, syn_errors = validate_synthetic(SYNTHETIC_DIR)
    enc_df, enc_summary, enc_errors = validate_encode(ENCODE_DIR)

    all_errors = jaspar_errors + syn_errors + enc_errors
    plots = generate_plots(syn_df, enc_df, profiles, DATASET_ANALYSIS_DIR)

    report = {
        "status": "PASSED" if not all_errors else "FAILED",
        "errors": all_errors,
        "jaspar": jaspar_summary,
        "synthetic": syn_summary,
        "encode": enc_summary,
        "plots_generated": [str(p.relative_to(PROJECT_ROOT)) for p in plots],
    }

    report_path = DATASET_ANALYSIS_DIR / "validation_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if all_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
