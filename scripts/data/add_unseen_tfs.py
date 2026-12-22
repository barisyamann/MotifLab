"""Expand data/encode_expanded/ to 8 Real Human ENCODE K562 GRCh38 TFs (1,900 peaks):
  - 3 Trained TF families (MAX, CTCF, REST: 300 each = 900 peaks, already cached)
  - 5 Genuinely UNSEEN TF families (YY1, GABPA [cached] + ELF1, EGR1, ATF2 [new]: 200 each = 1,000 peaks)
"""

from __future__ import annotations

import json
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

NEW_UNSEEN_SPECS = [
    (EncodeExperimentSpec(
        tf_name="ELF1", experiment_accession="ENCSR744CXJ", file_accession="ENCFF763MXW",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF763MXW/@@download/ENCFF763MXW.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR744CXJ/",
    ), "MA0473.2", 200),
    (EncodeExperimentSpec(
        tf_name="EGR1", experiment_accession="ENCSR000BNE", file_accession="ENCFF566PRZ",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF566PRZ/@@download/ENCFF566PRZ.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR000BNE/",
    ), "MA0162.3", 200),
    (EncodeExperimentSpec(
        tf_name="ATF2", experiment_accession="ENCSR014ARU", file_accession="ENCFF121HYT",
        genome_assembly="GRCh38", biosample="K562", output_type="IDR thresholded peaks",
        download_url="https://www.encodeproject.org/files/ENCFF121HYT/@@download/ENCFF121HYT.bed.gz",
        source_url="https://www.encodeproject.org/experiments/ENCSR014ARU/",
    ), "MA1632.2", 200),
]


def main() -> None:
    df_existing = pd.read_csv(OUT_DIR / "encode_dataset.csv")
    jmeta = json.loads((JASPAR_DIR / "jaspar_expanded_metadata.json").read_text())
    seen_seqs = set(df_existing["Sequence"].astype(str).str.upper())
    global_idx = len(df_existing)
    new_rows = []

    for spec, jid, target_n in NEW_UNSEEN_SPECS:
        if spec.tf_name in set(df_existing["TF_Name"]):
            print(f"[{spec.tf_name}] already present in encode_dataset.csv, skipping.")
            continue
        dst_j = JASPAR_DIR / f"{jid}.jaspar"
        if not dst_j.exists():
            download_jaspar_pfm(jid, JASPAR_DIR)
        prof = load_jaspar_profile(dst_j)
        jmeta[spec.tf_name] = {
            "jaspar_id": jid,
            "length": int(prof.ppm.shape[1]),
            "consensus": prof.consensus,
            "seen_during_transformer_training": False,
        }
        print(f"[{spec.tf_name}] JASPAR {jid}: len={prof.ppm.shape[1]}, consensus={prof.consensus}", flush=True)

        peak_path, _ = download_encode_peaks(spec=spec, raw_dir=RAW_DIR, overwrite=False)
        raw_peaks = parse_narrowpeak(peak_path, seq_length=128)
        candidates = select_non_overlapping_peaks(raw_peaks, max_peaks=min(len(raw_peaks), target_n + 40))
        print(f"[{spec.tf_name}] fetching {len(candidates)} real GRCh38 peaks...", flush=True)
        fetched = fetch_sequences_ensembl_grch38(candidates, batch_size=25, timeout=60, max_retries=3)

        kept = 0
        for p, seq in zip(candidates, fetched):
            if kept >= target_n:
                break
            if len(seq) != 128 or not validate_sequence(seq, allow_n=True) or (seq.count("N") / 128.0) > 0.05:
                continue
            if seq in seen_seqs:
                continue
            seen_seqs.add(seq)
            global_idx += 1
            kept += 1
            new_rows.append({
                "Sequence_ID": f"ENC_{spec.tf_name}_{global_idx:04d}",
                "TF_Name": spec.tf_name,
                "Seen_In_Training": False,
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
        print(f"[{spec.tf_name}] DONE -> kept {kept}/{target_n}", flush=True)

    df_all = pd.concat([df_existing, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else df_existing
    df_all.to_csv(OUT_DIR / "encode_dataset.csv", index=False)
    write_fasta(list(zip(df_all["Sequence_ID"], df_all["Sequence"])), OUT_DIR / "encode_dataset.fasta")
    (JASPAR_DIR / "jaspar_expanded_metadata.json").write_text(json.dumps(jmeta, indent=2) + "\n", encoding="utf-8")
    print(f"\nTotal real human ENCODE GRCh38 sequences: {len(df_all)} across {df_all['TF_Name'].nunique()} TFs")
    print(df_all.groupby(["TF_Name", "Seen_In_Training"]).size().to_string())


if __name__ == "__main__":
    main()
