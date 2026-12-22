"""Build an expanded real human ENCODE K562 GRCh38 biological dataset (1,300 sequences
across 5 human TFs: 3 trained TF families [MAX, CTCF, REST: 300 each] + 2 genuinely
UNSEEN TF families [YY1, GABPA: 200 each]) under data/encode_expanded/.

Reuses the 600 already-verified GRCh38 sequences from data/encode/encode_dataset.csv
so we never waste network calls re-fetching existing peaks.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.dna_utils import validate_sequence, write_fasta
from src.encode_loader import (
    EncodeExperimentSpec,
    download_encode_peaks,
    fetch_sequences_ensembl_grch38,
    parse_narrowpeak,
    select_non_overlapping_peaks,
)
from src.jaspar_loader import download_jaspar_pfm, load_jaspar_profile

OUT_DIR = PROJECT_ROOT / "data" / "encode_expanded"
JASPAR_DIR = OUT_DIR / "jaspar"
RAW_DIR = OUT_DIR / "raw"

SPECS = [
    (EncodeExperimentSpec(
        tf_name="MAX", experiment_accession="ENCSR158LJN", file_accession="ENCFF266YHW",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF266YHW/@@download/ENCFF266YHW.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR158LJN/",
    ), "MA0058.4", True, 300),
    (EncodeExperimentSpec(
        tf_name="CTCF", experiment_accession="ENCSR000DWE", file_accession="ENCFF778KEG",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF778KEG/@@download/ENCFF778KEG.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR000DWE/",
    ), "MA0139.2", True, 300),
    (EncodeExperimentSpec(
        tf_name="REST", experiment_accession="ENCSR054JMQ", file_accession="ENCFF572YTS",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF572YTS/@@download/ENCFF572YTS.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR054JMQ/",
    ), "MA0138.2", True, 300),
    (EncodeExperimentSpec(
        tf_name="YY1", experiment_accession="ENCSR000BKU", file_accession="ENCFF074OAM",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF074OAM/@@download/ENCFF074OAM.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR000BKU/",
    ), "MA0095.2", False, 200),
    (EncodeExperimentSpec(
        tf_name="GABPA", experiment_accession="ENCSR000BLO", file_accession="ENCFF489EME",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF489EME/@@download/ENCFF489EME.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR000BLO/",
    ), "MA0062.4", False, 200),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JASPAR_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing 600 sequences to reuse directly
    orig_df = pd.read_csv(PROJECT_ROOT / "data" / "encode" / "encode_dataset.csv")
    existing_by_coord: dict[tuple[str, int, int], str] = {
        (str(r["Chromosome"]), int(r["Genomic_Start"]), int(r["Genomic_End"])): str(r["Sequence"]).upper()
        for _, r in orig_df.iterrows()
    }

    jaspar_summary = {}
    all_rows = []
    seen_seqs: set[str] = set()
    global_idx = 0

    for spec, jid, is_trained, target_n in SPECS:
        dst_j = JASPAR_DIR / f"{jid}.jaspar"
        src_j = PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar"
        if src_j.exists() and not dst_j.exists():
            shutil.copy2(src_j, dst_j)
        elif not dst_j.exists():
            download_jaspar_pfm(jid, JASPAR_DIR)
        prof = load_jaspar_profile(dst_j)
        jaspar_summary[spec.tf_name] = {
            "jaspar_id": jid,
            "length": int(prof.ppm.shape[1]),
            "consensus": prof.consensus,
            "seen_during_transformer_training": is_trained,
        }

        # Reuse raw BED if already present in data/encode/raw/
        orig_bed = PROJECT_ROOT / "data" / "encode" / "raw" / f"{spec.file_accession}.bed.gz"
        dst_bed = RAW_DIR / f"{spec.file_accession}.bed.gz"
        if orig_bed.exists() and not dst_bed.exists():
            shutil.copy2(orig_bed, dst_bed)

        peak_path, _ = download_encode_peaks(spec=spec, raw_dir=RAW_DIR, overwrite=False)
        raw_peaks = parse_narrowpeak(peak_path, seq_length=128)
        candidates = select_non_overlapping_peaks(raw_peaks, max_peaks=min(len(raw_peaks), target_n + 40))

        # Split into already-cached coords vs. newly needed coords
        to_fetch = []
        to_fetch_idx = []
        seqs_resolved: list[str | None] = [None] * len(candidates)
        for i, p in enumerate(candidates):
            key = (str(p["Chromosome"]), int(p["Genomic_Start"]), int(p["Genomic_End"]))
            if key in existing_by_coord:
                seqs_resolved[i] = existing_by_coord[key]
            else:
                to_fetch.append(p)
                to_fetch_idx.append(i)

        print(f"[{spec.tf_name}] cached={len(candidates)-len(to_fetch)}, fetching={len(to_fetch)} from Ensembl/UCSC...", flush=True)
        if to_fetch:
            fetched = fetch_sequences_ensembl_grch38(to_fetch, batch_size=50, timeout=30, max_retries=2)
            for idx_c, s in zip(to_fetch_idx, fetched):
                seqs_resolved[idx_c] = s

        kept = 0
        for p, seq in zip(candidates, seqs_resolved):
            if kept >= target_n or seq is None:
                continue
            if len(seq) != 128 or not validate_sequence(seq, allow_n=True) or (seq.count("N") / 128.0) > 0.05:
                continue
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            global_idx += 1
            kept += 1
            all_rows.append({
                "Sequence_ID": f"ENC_{spec.tf_name}_{global_idx:04d}",
                "TF_Name": spec.tf_name,
                "Seen_In_Training": is_trained,
                "Experiment_Accession": spec.experiment_accession,
                "File_Accession": spec.file_accession,
                "Genome_Assembly": "GRCh38",
                "Chromosome": str(p["Chromosome"]),
                "Genomic_Start": int(p["Genomic_Start"]),
                "Genomic_End": int(p["Genomic_End"]),
                "Peak_Summit": int(p["Peak_Summit"]),
                "Signal_Value": float(p["Signal_Value"]),
                "Sequence": seq,
                "Source_URL": spec.source_url,
            })
        print(f"[{spec.tf_name}] DONE -> kept {kept}/{target_n} real GRCh38 sequences", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "encode_dataset.csv", index=False)
    write_fasta(list(zip(df["Sequence_ID"], df["Sequence"])), OUT_DIR / "encode_dataset.fasta")
    (JASPAR_DIR / "jaspar_expanded_metadata.json").write_text(
        json.dumps(jaspar_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nSaved {len(df)} real human ENCODE K562 GRCh38 sequences to {OUT_DIR / 'encode_dataset.csv'}")


if __name__ == "__main__":
    main()
