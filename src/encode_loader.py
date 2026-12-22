"""ENCODE ChIP-seq narrowPeak downloader and GRCh38 regional DNA sequence extractor.

Important scientific note:
    ENCODE ChIP-seq peak regions represent experimentally measured protein-DNA
    binding enrichment windows (~128 bp centered on the peak summit), NOT verified
    base-pair ground-truth motif coordinates. Therefore, this module intentionally
    omits motif start/end/mask labels for real biological sequences.
"""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd
import requests

from src.config import ENCODE_MAX_N_FRACTION, ENCODE_TARGET_PEAKS_PER_TF, SEQUENCE_LENGTH
from src.dna_utils import validate_sequence, write_fasta

CANONICAL_CHROMS = frozenset(
    [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
)

ENCODE_METADATA_COLUMNS = [
    "Sequence_ID",
    "TF_Name",
    "Experiment_Accession",
    "File_Accession",
    "Genome_Assembly",
    "Chromosome",
    "Genomic_Start",
    "Genomic_End",
    "Peak_Summit",
    "Signal_Value",
    "Sequence",
    "Source_URL",
]


@dataclass(frozen=True)
class EncodeExperimentSpec:
    """Verified ENCODE ChIP-seq experiment and IDR narrowPeak file specification."""

    tf_name: str
    experiment_accession: str
    file_accession: str
    genome_assembly: str
    biosample: str
    output_type: str
    download_url: str
    source_url: str


def check_encode_file_metadata(file_accession: str, timeout: int = 30) -> dict[str, object]:
    """Query ENCODE REST API file metadata to inspect size and assembly before downloading."""
    url = f"https://www.encodeproject.org/files/{file_accession}/?format=json"
    resp = requests.get(url, headers={"accept": "application/json"}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def download_encode_peaks(
    spec: EncodeExperimentSpec,
    raw_dir: str | Path,
    max_bytes: int = 50_000_000,
    overwrite: bool = False,
    timeout: int = 60,
) -> tuple[Path, int]:
    """Download an ENCODE narrowPeak ``.bed.gz`` file after checking its size.

    Args:
        spec: Verified ``EncodeExperimentSpec``.
        raw_dir: Directory for raw downloaded peak files (kept separate from outputs).
        max_bytes: Safety limit in bytes to prevent unintended large downloads.
        overwrite: Whether to re-download if already present.
        timeout: HTTP timeout in seconds.

    Returns:
        Tuple of ``(local_path, file_size_bytes)``.
    """
    out_dir = Path(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{spec.file_accession}.bed.gz"

    if dest.exists() and not overwrite:
        return dest, dest.stat().st_size

    meta = check_encode_file_metadata(spec.file_accession, timeout=timeout)
    remote_size = meta.get("file_size")
    if isinstance(remote_size, int) and remote_size > max_bytes:
        raise ValueError(
            f"Refusing to download {spec.file_accession}: size {remote_size} bytes "
            f"exceeds limit {max_bytes} bytes."
        )
    if meta.get("assembly") and meta.get("assembly") != spec.genome_assembly:
        raise ValueError(
            f"Assembly mismatch for {spec.file_accession}: expected {spec.genome_assembly}, "
            f"got {meta.get('assembly')}."
        )

    with requests.get(spec.download_url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = 0
        with dest.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    total += len(chunk)
                    if total > max_bytes:
                        dest.unlink(missing_ok=True)
                        raise ValueError(
                            f"Download aborted for {spec.file_accession}: exceeded {max_bytes} bytes."
                        )
                    handle.write(chunk)

    return dest, dest.stat().st_size


def parse_narrowpeak(
    path: str | Path,
    seq_length: int = SEQUENCE_LENGTH,
    allowed_chroms: frozenset[str] = CANONICAL_CHROMS,
) -> list[dict[str, object]]:
    """Parse an ENCODE narrowPeak BED file (plain or ``.gz``) into summit windows.

    narrowPeak columns (0-based, end-exclusive BED6+4):
        0: chrom, 1: chromStart, 2: chromEnd, 3: name, 4: score, 5: strand,
        6: signalValue, 7: pValue, 8: qValue, 9: peak (0-based offset from chromStart).

    Each peak is converted to a ``seq_length``-bp window centered on the peak summit:
        ``summit = chromStart + peak_offset`` (or midpoint if ``peak_offset < 0``),
        ``genomic_start = summit - seq_length // 2``,
        ``genomic_end = genomic_start + seq_length``.
    """
    file_path = Path(path)
    half_left = seq_length // 2
    peaks: list[dict[str, object]] = []

    opener = gzip.open if file_path.suffix == ".gz" else open
    with opener(file_path, "rt", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.split("\t")
            if len(parts) < 10:
                continue
            chrom = parts[0]
            if chrom not in allowed_chroms:
                continue
            chrom_start = int(parts[1])
            chrom_end = int(parts[2])
            signal_value = float(parts[6])
            peak_offset = int(parts[9])

            summit = (
                chrom_start + peak_offset
                if peak_offset >= 0
                else (chrom_start + chrom_end) // 2
            )
            genomic_start = summit - half_left
            genomic_end = genomic_start + seq_length
            if genomic_start < 0:
                continue

            peaks.append(
                {
                    "Chromosome": chrom,
                    "Genomic_Start": genomic_start,
                    "Genomic_End": genomic_end,
                    "Peak_Summit": summit,
                    "Signal_Value": signal_value,
                }
            )

    return peaks


def select_non_overlapping_peaks(
    peaks: Sequence[dict[str, object]],
    max_peaks: int = 240,
) -> list[dict[str, object]]:
    """Select highest-signal non-overlapping peak windows.

    Peaks are ranked by ``Signal_Value`` descending. A candidate window
    ``[start, end)`` is accepted only if it does not overlap any previously
    accepted window on the same chromosome.
    """
    ranked = sorted(peaks, key=lambda p: float(p["Signal_Value"]), reverse=True)
    accepted: list[dict[str, object]] = []
    intervals_by_chrom: dict[str, list[tuple[int, int]]] = {}

    for peak in ranked:
        if len(accepted) >= max_peaks:
            break
        chrom = str(peak["Chromosome"])
        start = int(peak["Genomic_Start"])
        end = int(peak["Genomic_End"])

        existing = intervals_by_chrom.setdefault(chrom, [])
        if any(start < ex_end and ex_start < end for ex_start, ex_end in existing):
            continue

        existing.append((start, end))
        accepted.append(peak)

    return accepted


def fetch_sequences_ensembl_grch38(
    peaks: Sequence[dict[str, object]],
    batch_size: int = 25,
    timeout: int = 45,
    max_retries: int = 3,
) -> list[str]:
    """Fetch GRCh38 DNA sequences in batches via the Ensembl REST API (with UCSC fallback).

    Coordinate conversion:
        Zero-based, end-exclusive BED coordinates ``[start, end)`` convert to
        Ensembl's 1-based inclusive region string ``"{chrom_no_chr}:{start + 1}..{end}:1"``.
    """
    url = "https://rest.ensembl.org/sequence/region/human"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    sequences: list[str] = []

    for offset in range(0, len(peaks), batch_size):
        batch = peaks[offset : offset + batch_size]
        region_strs = [
            f"{str(p['Chromosome']).removeprefix('chr')}:{int(p['Genomic_Start']) + 1}..{int(p['Genomic_End'])}:1"
            for p in batch
        ]

        payload = None
        for attempt in range(max_retries):
            response = requests.post(
                url,
                headers=headers,
                json={"regions": region_strs},
                timeout=timeout,
            )
            if response.status_code == 200:
                payload = response.json()
                break
            if response.status_code in (429, 500, 502, 503, 504):
                retry_after = float(response.headers.get("Retry-After", str(1.5 * (attempt + 1))))
                time.sleep(retry_after)
                continue
            response.raise_for_status()

        if payload is not None and len(payload) == len(batch):
            for item in payload:
                sequences.append(str(item["seq"]).upper())
        else:
            # Fallback to UCSC hg38/GRCh38 REST API for this batch
            for p in batch:
                seq = fetch_sequence_ucsc_hg38(
                    chrom=str(p["Chromosome"]),
                    start=int(p["Genomic_Start"]),
                    end=int(p["Genomic_End"]),
                    timeout=timeout,
                )
                sequences.append(seq)

        time.sleep(0.15)

    return sequences


def fetch_sequence_ucsc_hg38(
    chrom: str,
    start: int,
    end: int,
    timeout: int = 30,
) -> str:
    """Fetch a single GRCh38/hg38 sequence via the UCSC Genome Browser REST API."""
    url = (
        f"https://api.genome.ucsc.edu/getData/sequence"
        f"?genome=hg38;chrom={chrom};start={start};end={end}"
    )
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return str(resp.json()["dna"]).upper()


def build_encode_dataset(
    specs: Sequence[EncodeExperimentSpec],
    output_dir: str | Path,
    target_per_tf: int = ENCODE_TARGET_PEAKS_PER_TF,
    seq_length: int = SEQUENCE_LENGTH,
    max_n_fraction: float = ENCODE_MAX_N_FRACTION,
    overwrite_downloads: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Download ENCODE peaks, retrieve GRCh38 sequences, filter, and save CSV/FASTA.

    Returns:
        Tuple of ``(encode_dataframe, provenance_summary_dict)``.
    """
    out_dir = Path(output_dir)
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    all_rows: list[dict[str, object]] = []
    seen_sequences: set[str] = set()
    source_records: list[dict[str, object]] = []
    global_idx = 0

    for spec in specs:
        if spec.genome_assembly != "GRCh38":
            raise ValueError(
                f"Expected GRCh38 assembly for {spec.tf_name}, got {spec.genome_assembly}."
            )

        peak_path, file_size = download_encode_peaks(
            spec=spec,
            raw_dir=raw_dir,
            overwrite=overwrite_downloads,
        )
        raw_peaks = parse_narrowpeak(peak_path, seq_length=seq_length)
        # Request a modest buffer above target_per_tf to absorb N-rich or duplicate filtering
        candidate_count = min(len(raw_peaks), max(target_per_tf + 50, int(target_per_tf * 1.25)))
        candidates = select_non_overlapping_peaks(raw_peaks, max_peaks=candidate_count)
        fetched_seqs = fetch_sequences_ensembl_grch38(candidates)

        kept_for_tf = 0
        filtered_invalid_or_n = 0
        filtered_duplicates = 0

        for peak, seq in zip(candidates, fetched_seqs):
            if kept_for_tf >= target_per_tf:
                break
            if len(seq) != seq_length or not validate_sequence(seq, allow_n=True):
                filtered_invalid_or_n += 1
                continue
            n_frac = seq.count("N") / seq_length
            if n_frac > max_n_fraction:
                filtered_invalid_or_n += 1
                continue
            if seq in seen_sequences:
                filtered_duplicates += 1
                continue

            seen_sequences.add(seq)
            global_idx += 1
            kept_for_tf += 1
            all_rows.append(
                {
                    "Sequence_ID": f"ENC_{spec.tf_name}_{global_idx:04d}",
                    "TF_Name": spec.tf_name,
                    "Experiment_Accession": spec.experiment_accession,
                    "File_Accession": spec.file_accession,
                    "Genome_Assembly": spec.genome_assembly,
                    "Chromosome": str(peak["Chromosome"]),
                    "Genomic_Start": int(peak["Genomic_Start"]),
                    "Genomic_End": int(peak["Genomic_End"]),
                    "Peak_Summit": int(peak["Peak_Summit"]),
                    "Signal_Value": float(peak["Signal_Value"]),
                    "Sequence": seq,
                    "Source_URL": spec.source_url,
                }
            )

        source_entry = asdict(spec)
        source_entry.update(
            {
                "raw_file": f"raw/{peak_path.name}",
                "file_size_bytes": file_size,
                "total_canonical_peaks": len(raw_peaks),
                "candidates_evaluated": len(candidates),
                "sequences_kept": kept_for_tf,
                "filtered_invalid_or_n": filtered_invalid_or_n,
                "filtered_duplicates": filtered_duplicates,
                "retrieved_at": retrieved_at,
                "sequence_retrieval_source": "Ensembl REST API (GRCh38 / human)",
            }
        )
        source_records.append(source_entry)

    df = pd.DataFrame(all_rows, columns=ENCODE_METADATA_COLUMNS)
    csv_path = out_dir / "encode_dataset.csv"
    df.to_csv(csv_path, index=False)

    fasta_path = out_dir / "encode_dataset.fasta"
    fasta_records = [
        (
            f"{row['Sequence_ID']}|{row['TF_Name']}|{row['Experiment_Accession']}|"
            f"{row['Chromosome']}:{row['Genomic_Start']}-{row['Genomic_End']}",
            str(row["Sequence"]),
        )
        for _, row in df.iterrows()
    ]
    write_fasta(fasta_records, fasta_path)

    provenance = {
        "retrieved_at": retrieved_at,
        "genome_assembly": "GRCh38",
        "sequence_length": seq_length,
        "max_n_fraction": max_n_fraction,
        "total_sequences": len(df),
        "ground_truth_motif_labels": False,
        "note": (
            "ENCODE ChIP-seq peak summit windows are real biological binding regions "
            "without base-pair ground-truth motif coordinate annotations."
        ),
        "sources": source_records,
    }
    meta_path = out_dir / "encode_sources_metadata.json"
    meta_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return df, provenance
