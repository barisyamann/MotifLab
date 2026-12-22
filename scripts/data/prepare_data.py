"""End-to-end data preparation script for MotifLab (Stage 2).

Downloads verified JASPAR human TF PFM profiles, generates the stratified synthetic
DNA motif dataset (plus controlled test mutation variants), and downloads ENCODE
GRCh38 IDR-thresholded ChIP-seq peaks to extract real biological DNA sequences.

Usage:
    python scripts/data/prepare_data.py --smoke
    python scripts/data/prepare_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BACKGROUND_GC_CONTENT,
    DEFAULT_PSEUDOCOUNT,
    ENCODE_DIR,
    ENCODE_MAX_N_FRACTION,
    ENCODE_TARGET_PEAKS_PER_TF,
    JASPAR_DIR,
    MUTATION_RATES,
    POSITIVE_RATIO,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    SPLIT_COUNTS,
    SYNTHETIC_DIR,
    get_device_info,
    set_random_seed,
)
from src.dataset_generator import (  # noqa: E402
    generate_controlled_mutation_variants,
    generate_synthetic_dataset,
    save_synthetic_dataset,
)
from src.encode_loader import EncodeExperimentSpec, build_encode_dataset  # noqa: E402
from src.jaspar_loader import fetch_and_save_jaspar_profiles  # noqa: E402

# Verified JASPAR CORE Vertebrates (Homo sapiens) profiles with distinct lengths:
# MAX (6 bp), CTCF (15 bp), REST (21 bp)
SELECTED_JASPAR_IDS = [
    "MA0058.4",  # MAX  (6 bp, bHLH-ZIP)
    "MA0139.2",  # CTCF (15 bp, C2H2 zinc finger)
    "MA0138.2",  # REST (21 bp, C2H2 zinc finger / NRSE repressor)
]

# Verified ENCODE TF ChIP-seq IDR-thresholded narrowPeak files (Homo sapiens, K562, GRCh38)
SELECTED_ENCODE_SPECS = [
    EncodeExperimentSpec(
        tf_name="MAX",
        experiment_accession="ENCSR158LJN",
        file_accession="ENCFF266YHW",
        genome_assembly="GRCh38",
        biosample="K562",
        output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF266YHW/@@download/ENCFF266YHW.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR158LJN/",
    ),
    EncodeExperimentSpec(
        tf_name="CTCF",
        experiment_accession="ENCSR000DWE",
        file_accession="ENCFF778KEG",
        genome_assembly="GRCh38",
        biosample="K562",
        output_type="conservative IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF778KEG/@@download/ENCFF778KEG.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR000DWE/",
    ),
    EncodeExperimentSpec(
        tf_name="REST",
        experiment_accession="ENCSR054JMQ",
        file_accession="ENCFF572YTS",
        genome_assembly="GRCh38",
        biosample="K562",
        output_type="conservative IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF572YTS/@@download/ENCFF572YTS.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR054JMQ/",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare JASPAR, synthetic, and ENCODE datasets.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small smoke test (120 synthetic sequences, 15 ENCODE peaks per TF) in temporary smoke subdirs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download JASPAR and ENCODE source files even if already cached locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_random_seed(RANDOM_SEED)
    print("Device info:", get_device_info())

    print("\n[1/3] Fetching verified JASPAR profiles...")
    profiles = fetch_and_save_jaspar_profiles(
        matrix_ids=SELECTED_JASPAR_IDS,
        output_dir=JASPAR_DIR,
        pseudocount=DEFAULT_PSEUDOCOUNT,
        overwrite=args.overwrite,
    )
    for p in profiles:
        print(
            f"  - {p.tf_name} ({p.jaspar_id}): length={p.motif_length}, "
            f"consensus={p.consensus}, organism={p.organism}"
        )

    if args.smoke:
        split_counts = {"train": 60, "val": 30, "test": 30}
        syn_out = SYNTHETIC_DIR / "smoke"
        enc_out = ENCODE_DIR / "smoke"
        target_per_tf = 15
        print("\nRunning in SMOKE TEST mode...")
    else:
        split_counts = dict(SPLIT_COUNTS)
        syn_out = SYNTHETIC_DIR
        enc_out = ENCODE_DIR
        target_per_tf = ENCODE_TARGET_PEAKS_PER_TF

    print("\n[2/3] Generating synthetic DNA dataset...")
    syn_df = generate_synthetic_dataset(
        profiles=profiles,
        split_counts=split_counts,
        seq_length=SEQUENCE_LENGTH,
        positive_ratio=POSITIVE_RATIO,
        gc_prob=BACKGROUND_GC_CONTENT,
        mutation_rates=MUTATION_RATES,
        seed=RANDOM_SEED,
    )
    saved_syn = save_synthetic_dataset(syn_df, syn_out, prefix="synthetic_dataset")
    print(f"  Generated {len(syn_df)} synthetic sequences -> {saved_syn['csv']}")

    test_df = syn_df[syn_df["Split"] == "test"]
    variants_df = generate_controlled_mutation_variants(
        test_df=test_df,
        mutation_rates=MUTATION_RATES,
        seed=RANDOM_SEED + 1000,
    )
    variants_path = syn_out / "test_mutation_variants.csv"
    variants_df.to_csv(variants_path, index=False)
    print(
        f"  Generated {len(variants_df)} controlled test mutation variants -> {variants_path}"
    )

    print("\n[3/3] Fetching ENCODE ChIP-seq biological dataset (GRCh38)...")
    enc_df, enc_meta = build_encode_dataset(
        specs=SELECTED_ENCODE_SPECS,
        output_dir=enc_out,
        target_per_tf=target_per_tf,
        seq_length=SEQUENCE_LENGTH,
        max_n_fraction=ENCODE_MAX_N_FRACTION,
        overwrite_downloads=args.overwrite,
    )
    print(f"  Built {len(enc_df)} ENCODE sequences -> {enc_out / 'encode_dataset.csv'}")
    for src_info in enc_meta["sources"]:
        print(
            f"  - {src_info['tf_name']} ({src_info['experiment_accession']} / "
            f"{src_info['file_accession']}): kept={src_info['sequences_kept']} "
            f"(raw_peaks={src_info['total_canonical_peaks']}, "
            f"file_size={src_info['file_size_bytes']} bytes)"
        )

    print("\nData preparation completed successfully.")


if __name__ == "__main__":
    main()
