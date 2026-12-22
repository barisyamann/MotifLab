"""Unit tests for ENCODE narrowPeak parsing and non-overlapping peak selection."""

from __future__ import annotations

import gzip
from pathlib import Path

from src.encode_loader import parse_narrowpeak, select_non_overlapping_peaks

SAMPLE_NARROWPEAK = "\n".join(
    [
        "chr1\t1000\t1400\t.\t1000\t.\t250.5\t-1\t4.5\t200",
        "chr1\t1020\t1420\t.\t900\t.\t180.0\t-1\t4.1\t200",  # overlaps peak 1 summit window
        "chr1\t2000\t2400\t.\t800\t.\t310.2\t-1\t4.9\t150",  # highest signal, non-overlapping
        "chrUn_KI270302v1\t500\t900\t.\t1000\t.\t999.0\t-1\t5.0\t200",  # non-canonical chrom
        "chr2\t10\t50\t.\t500\t.\t100.0\t-1\t3.0\t10",  # summit=20 -> start=-44 (skipped)
    ]
) + "\n"


def test_parse_narrowpeak_plain_and_gzip(tmp_path: Path) -> None:
    bed_path = tmp_path / "peaks.bed"
    bed_path.write_text(SAMPLE_NARROWPEAK, encoding="utf-8")
    peaks = parse_narrowpeak(bed_path, seq_length=128)

    # Non-canonical chrom and negative-start peak must be excluded
    assert len(peaks) == 3
    first = peaks[0]
    assert first["Chromosome"] == "chr1"
    assert first["Peak_Summit"] == 1200
    assert first["Genomic_Start"] == 1200 - 64
    assert first["Genomic_End"] == 1200 + 64
    assert first["Genomic_End"] - first["Genomic_Start"] == 128

    gz_path = tmp_path / "peaks.bed.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
        handle.write(SAMPLE_NARROWPEAK)
    gz_peaks = parse_narrowpeak(gz_path, seq_length=128)
    assert gz_peaks == peaks


def test_select_non_overlapping_peaks_prefers_highest_signal(tmp_path: Path) -> None:
    bed_path = tmp_path / "peaks.bed"
    bed_path.write_text(SAMPLE_NARROWPEAK, encoding="utf-8")
    peaks = parse_narrowpeak(bed_path, seq_length=128)

    selected = select_non_overlapping_peaks(peaks, max_peaks=10)
    # Peak at chr1:2150 (signal 310.2) and chr1:1200 (signal 250.5) kept; chr1:1220 (180.0) dropped
    assert len(selected) == 2
    assert selected[0]["Signal_Value"] == 310.2
    assert selected[1]["Signal_Value"] == 250.5
    assert selected[0]["Peak_Summit"] == 2150
    assert selected[1]["Peak_Summit"] == 1200
