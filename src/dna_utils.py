"""Core DNA sequence processing utilities built from scratch with Python and NumPy.

All motif coordinates follow the zero-based, end-exclusive convention ``[start, end)``
(for example, ``start=5, end=11`` represents a 6-bp motif covering indices 5..10).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

VALID_DNA_BASES = frozenset("ACGT")
VALID_DNA_BASES_WITH_N = frozenset("ACGTN")
BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
COMPLEMENT_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def read_fasta(path: str | Path) -> list[tuple[str, str]]:
    """Read DNA sequences from a FASTA-formatted file.

    Biological purpose:
        FASTA is the standard plain-text interchange format for biological nucleotide
        sequences, where each record starts with a ``>`` header line followed by one
        or more sequence lines.

    Args:
        path: Path to the FASTA file.

    Returns:
        List of ``(header, sequence)`` tuples with uppercase sequences.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If sequence lines appear before a header or a record is empty.
    """
    file_path = Path(path)
    records: list[tuple[str, str]] = []
    current_header: str | None = None
    seq_chunks: list[str] = []

    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_header is not None:
                    sequence = "".join(seq_chunks).upper()
                    if not sequence:
                        raise ValueError(
                            f"Empty sequence for FASTA header '{current_header}'."
                        )
                    records.append((current_header, sequence))
                current_header = line[1:].strip()
                if not current_header:
                    raise ValueError(f"Empty FASTA header at line {line_num}.")
                seq_chunks = []
            else:
                if current_header is None:
                    raise ValueError(
                        f"Sequence data found before any FASTA header at line {line_num}."
                    )
                seq_chunks.append(line)

    if current_header is not None:
        sequence = "".join(seq_chunks).upper()
        if not sequence:
            raise ValueError(f"Empty sequence for FASTA header '{current_header}'.")
        records.append((current_header, sequence))

    return records


def write_fasta(
    records: Iterable[tuple[str, str]],
    path: str | Path,
    line_width: int = 80,
) -> Path:
    """Write DNA sequence records to a FASTA file.

    Biological purpose:
        Persists DNA sequences with their identifiers in standard FASTA format so they
        can be inspected, archived, or consumed by downstream bioinformatics tools.

    Args:
        records: Iterable of ``(header, sequence)`` tuples.
        path: Output file path. Parent directories are created automatically.
        line_width: Maximum characters per sequence line (``<= 0`` disables wrapping).

    Returns:
        Path to the written FASTA file.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as handle:
        for header, seq in records:
            clean_header = str(header).strip().lstrip(">")
            clean_seq = str(seq).strip().upper()
            if not clean_header:
                raise ValueError("FASTA header cannot be empty.")
            if not clean_seq:
                raise ValueError(f"FASTA sequence for '{clean_header}' cannot be empty.")
            handle.write(f">{clean_header}\n")
            if line_width > 0:
                for idx in range(0, len(clean_seq), line_width):
                    handle.write(clean_seq[idx : idx + line_width] + "\n")
            else:
                handle.write(clean_seq + "\n")

    return file_path


def validate_sequence(seq: str, allow_n: bool = True) -> bool:
    """Check whether a string is a valid non-empty DNA sequence.

    Biological purpose:
        Ensures that sequences contain only canonical DNA nucleotides
        (Adenine, Cytosine, Guanine, Thymine) and optionally the IUPAC ambiguous
        base ``N``, preventing silent corruption in downstream motif models.

    Args:
        seq: Candidate DNA sequence.
        allow_n: Whether the ambiguous nucleotide ``N`` is permitted.

    Returns:
        ``True`` if valid and non-empty, otherwise ``False``.
    """
    if not isinstance(seq, str) or len(seq) == 0:
        return False
    allowed = VALID_DNA_BASES_WITH_N if allow_n else VALID_DNA_BASES
    return set(seq.upper()).issubset(allowed)


def _require_valid_sequence(seq: str, allow_n: bool = True) -> str:
    """Normalize a DNA sequence to uppercase or raise ValueError if invalid."""
    if not validate_sequence(seq, allow_n=allow_n):
        raise ValueError(
            f"Invalid DNA sequence (allow_n={allow_n}): {seq!r}"
        )
    return seq.upper()


def complement(seq: str) -> str:
    """Compute the Watson-Crick complementary DNA strand (without reversing).

    Biological purpose:
        In double-stranded DNA, base pairing maps A <-> T and C <-> G
        (with ambiguous base N remaining N).

    Args:
        seq: DNA sequence over ``{A, C, G, T, N}``.

    Returns:
        Uppercase complementary sequence of the same length.
    """
    clean = _require_valid_sequence(seq, allow_n=True)
    return clean.translate(COMPLEMENT_TABLE)


def reverse_complement(seq: str) -> str:
    """Compute the 5'->3' reverse complement of a DNA sequence.

    Biological purpose:
        DNA strands are antiparallel, and transcription factors can bind either the
        forward or reverse strand. The reverse complement gives the opposite strand
        in standard 5'->3' reading orientation.

    Args:
        seq: DNA sequence over ``{A, C, G, T, N}``.

    Returns:
        Uppercase 5'->3' reverse complementary DNA sequence.
    """
    return complement(seq)[::-1]


def gc_content(seq: str, ignore_n: bool = True) -> float:
    """Compute the GC fraction of a DNA sequence.

    Mathematical & biological purpose:
        Calculates ``(count(G) + count(C)) / N_eff``, where ``N_eff`` is the number
        of unambiguous bases ``(A, C, G, T)`` when ``ignore_n=True``, or total
        sequence length when ``ignore_n=False``. GC content reflects thermal stability
        and genomic background composition (e.g., CpG islands vs. AT-rich regions).

    Args:
        seq: DNA sequence over ``{A, C, G, T, N}``.
        ignore_n: If ``True``, exclude ``N`` positions from the denominator.

    Returns:
        GC fraction in ``[0.0, 1.0]``.

    Raises:
        ValueError: If sequence is invalid or has zero unambiguous bases when
            ``ignore_n=True``.
    """
    clean = _require_valid_sequence(seq, allow_n=True)
    gc_count = clean.count("G") + clean.count("C")
    if ignore_n:
        denom = len(clean) - clean.count("N")
        if denom == 0:
            raise ValueError("Cannot compute GC content: sequence contains only 'N'.")
    else:
        denom = len(clean)
    return gc_count / denom


def one_hot_encode(seq: str, n_value: float = 0.0) -> np.ndarray:
    """Encode a DNA sequence as a 2D one-hot matrix of shape ``(L, 4)``.

    Mathematical purpose:
        Maps categorical nucleotides into orthogonal unit vectors in ``R^4`` with
        channel ordering ``[A, C, G, T]`` suitable for neural networks (CNNs,
        Transformers) and vectorized PWM scoring. Ambiguous ``N`` positions are
        filled with ``n_value`` across all four channels (default ``0.0``).

    Args:
        seq: DNA sequence of length ``L`` over ``{A, C, G, T, N}``.
        n_value: Fill value for ``N`` rows across the 4 channels.

    Returns:
        ``np.ndarray`` of shape ``(L, 4)`` and dtype ``np.float32``.
    """
    clean = _require_valid_sequence(seq, allow_n=True)
    int_encoded = integer_encode(clean)
    encoded = np.zeros((len(clean), 4), dtype=np.float32)

    valid_mask = int_encoded < 4
    valid_indices = np.nonzero(valid_mask)[0]
    encoded[valid_indices, int_encoded[valid_mask]] = 1.0

    if n_value != 0.0:
        n_mask = int_encoded == 4
        if np.any(n_mask):
            encoded[n_mask, :] = float(n_value)

    return encoded


def integer_encode(seq: str) -> np.ndarray:
    """Encode a DNA sequence as a 1D integer index array of shape ``(L,)``.

    Mathematical purpose:
        Provides a compact discrete representation ``A->0, C->1, G->2, T->3, N->4``
        for embedding layers, indexing into position probability matrices, and fast
        NumPy vectorized comparisons.

    Args:
        seq: DNA sequence of length ``L`` over ``{A, C, G, T, N}``.

    Returns:
        ``np.ndarray`` of shape ``(L,)`` and dtype ``np.int64``.
    """
    clean = _require_valid_sequence(seq, allow_n=True)
    return np.fromiter(
        (BASE_TO_INT[base] for base in clean),
        dtype=np.int64,
        count=len(clean),
    )


def sliding_window(
    seq: str,
    window_size: int,
    step: int = 1,
) -> list[tuple[int, int, str]]:
    """Extract fixed-length subsequences across a DNA sequence with coordinates.

    Mathematical & biological purpose:
        Scans a sequence of length ``L`` with a window of width ``W`` and stride
        ``step``, producing ``(start, end, subseq)`` tuples using zero-based,
        end-exclusive coordinates ``[start, start + W)``. This is the core scanning
        primitive for PWM scoring, k-mer extraction, and motif search.

    Args:
        seq: Valid DNA sequence.
        window_size: Length ``W`` of each window (must be ``>= 1``).
        step: Step size between consecutive windows (must be ``>= 1``).

    Returns:
        List of ``(start, end, subseq)`` tuples. Returns an empty list if
        ``window_size > len(seq)``.
    """
    clean = _require_valid_sequence(seq, allow_n=True)
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}.")
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}.")
    if window_size > len(clean):
        return []

    return [
        (start, start + window_size, clean[start : start + window_size])
        for start in range(0, len(clean) - window_size + 1, step)
    ]


def generate_kmers(seq: str, k: int, include_n: bool = False) -> list[str]:
    """Generate all contiguous k-mers of length ``k`` from a DNA sequence.

    Biological purpose:
        Decomposes a DNA sequence into overlapping ``k``-length words used in
        k-mer enrichment analysis (M1) and background sequence modeling.

    Args:
        seq: Valid DNA sequence.
        k: Length of each k-mer (must be ``>= 1``).
        include_n: If ``False`` (default), omit k-mers containing ``N``.

    Returns:
        List of uppercase k-mer strings in positional order.
    """
    windows = sliding_window(seq, window_size=k, step=1)
    if include_n:
        return [subseq for _, _, subseq in windows]
    return [subseq for _, _, subseq in windows if "N" not in subseq]


def hamming_distance(seq1: str, seq2: str) -> int:
    """Compute the Hamming distance between two equal-length DNA sequences.

    Mathematical & biological purpose:
        Counts the number of nucleotide positions ``i`` where ``seq1[i] != seq2[i]``.
        Quantifies point-mutation divergence between a sampled motif instance and
        a consensus or mutated motif.

    Args:
        seq1: First DNA sequence.
        seq2: Second DNA sequence of equal length.

    Returns:
        Integer count of mismatched positions.

    Raises:
        ValueError: If either sequence is invalid or their lengths differ.
    """
    clean1 = _require_valid_sequence(seq1, allow_n=True)
    clean2 = _require_valid_sequence(seq2, allow_n=True)
    if len(clean1) != len(clean2):
        raise ValueError(
            f"Sequences must have equal length for Hamming distance "
            f"({len(clean1)} != {len(clean2)})."
        )
    arr1 = integer_encode(clean1)
    arr2 = integer_encode(clean2)
    return int(np.count_nonzero(arr1 != arr2))


def create_motif_mask(
    seq_length: int,
    start: int | None,
    end: int | None,
) -> np.ndarray:
    """Create a binary motif mask of length ``seq_length`` using ``[start, end)``.

    Mathematical & biological purpose:
        Produces a per-nucleotide binary label vector ``m in {0, 1}^L`` where
        ``m[i] = 1`` for ``start <= i < end`` and ``0`` elsewhere. For negative
        examples without an implanted motif (``start`` and ``end`` both ``None`` or
        both ``-1``), returns an all-zero vector.

    Args:
        seq_length: Total DNA sequence length ``L`` (must be ``>= 1``).
        start: Zero-based inclusive motif start index, or ``None`` / ``-1``.
        end: Zero-based exclusive motif end index, or ``None`` / ``-1``.

    Returns:
        ``np.ndarray`` of shape ``(seq_length,)`` and dtype ``np.int8``.
    """
    if seq_length < 1:
        raise ValueError(f"seq_length must be >= 1, got {seq_length}.")

    mask = np.zeros(seq_length, dtype=np.int8)

    if (start is None and end is None) or (start == -1 and end == -1):
        return mask

    if start is None or end is None:
        raise ValueError(
            f"Both start and end must be provided or both None/-1, got start={start}, end={end}."
        )
    if start < 0 or end > seq_length or start >= end:
        raise ValueError(
            f"Invalid motif coordinates [{start}, {end}) for seq_length={seq_length}."
        )

    mask[start:end] = 1
    return mask
