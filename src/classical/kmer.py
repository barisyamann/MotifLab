"""M1 — K-mer motif discovery.

Count recurring DNA windows, compare their frequencies with the background,
then find the best matching position in each sequence. Only observed A/C/G/T
windows are counted. The default ranking prioritizes recurrence, then enrichment.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from typing import Sequence

import numpy as np

from src.classical.pwm import compute_background_probabilities, rc_to_forward_coords
from src.dna_utils import (
    BASE_TO_INT,
    generate_kmers,
    hamming_distance,
    reverse_complement,
    sliding_window,
    validate_sequence,
)


def _validate_k(k: int, sequences: Sequence[str]) -> None:
    """Validate k-mer length against input sequences."""
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be a positive integer >= 1, got {k!r}.")
    if len(sequences) == 0:
        raise ValueError("sequences must not be empty.")
    max_len = max(len(s) for s in sequences)
    if k > max_len:
        raise ValueError(f"k ({k}) exceeds maximum sequence length ({max_len}).")


def count_kmers(
    sequences: Sequence[str],
    k: int,
    both_strands: bool = False,
) -> Counter[str]:
    """Count only observed canonical (A/C/G/T) k-mers across DNA sequences.

    Reuses ``src.dna_utils.generate_kmers`` and stores counts in a sparse ``Counter``
    without enumerating all ``4^k`` combinations.

    Args:
        sequences: Collection of DNA sequences.
        k: K-mer length (``>= 1``).
        both_strands: If ``True``, also count k-mers from the reverse complement of
            each sequence.

    Returns:
        ``Counter`` mapping each observed uppercase k-mer to its integer count.
    """
    _validate_k(k, sequences)
    counts: Counter[str] = Counter()
    for seq in sequences:
        if not validate_sequence(seq, allow_n=True):
            raise ValueError(f"Invalid DNA sequence: {seq!r}")
        if len(seq) < k:
            continue
        counts.update(generate_kmers(seq, k=k, include_n=False))
        if both_strands:
            rc_seq = reverse_complement(seq)
            counts.update(generate_kmers(rc_seq, k=k, include_n=False))
    return counts


def compute_kmer_frequencies(kmer_counts: Counter[str] | dict[str, int]) -> dict[str, float]:
    """Convert observed k-mer counts into empirical frequencies summing to 1.0."""
    total = sum(kmer_counts.values())
    if total <= 0:
        return {}
    return {kmer: count / total for kmer, count in kmer_counts.items()}


def expected_kmer_frequency(
    kmer: str,
    background_probs: np.ndarray | Sequence[float],
) -> float:
    """Compute expected k-mer probability under a 0th-order i.i.d. background model.

    Evaluated in log-space ``exp(sum_j ln B(w_j))`` to maintain numerical accuracy
    for long k-mers (e.g., ``k = 15`` or ``k = 21``).
    """
    if not validate_sequence(kmer, allow_n=False):
        raise ValueError(f"Invalid canonical k-mer: {kmer!r}")
    bg = np.asarray(background_probs, dtype=np.float64)
    if bg.shape != (4,) or np.any(bg <= 0.0):
        raise ValueError("background_probs must be a positive length-4 array [A, C, G, T].")
    bg = bg / bg.sum()
    log_bg = np.log(bg)
    log_prob = sum(float(log_bg[BASE_TO_INT[ch]]) for ch in kmer.upper())
    return float(math.exp(log_prob))


def compute_kmer_enrichment(
    kmer_counts: Counter[str] | dict[str, int],
    background_probs: np.ndarray | Sequence[float],
) -> list[dict[str, object]]:
    """Compute background-normalized enrichment scores for all observed k-mers.

    For each observed k-mer ``w``:
        - ``observed_freq = count(w) / total_kmers``
        - ``expected_freq = prod_j B(w_j)``
        - ``enrichment_ratio = observed_freq / expected_freq``
        - ``log2_enrichment = log2(observed_freq / expected_freq)``
    """
    total = sum(kmer_counts.values())
    if total <= 0:
        return []

    bg = np.asarray(background_probs, dtype=np.float64)
    if bg.shape != (4,) or np.any(bg <= 0.0):
        raise ValueError("background_probs must be a positive length-4 array [A, C, G, T].")
    bg = bg / bg.sum()
    log2_bg = np.log2(bg)
    log2_total = math.log2(total)

    records: list[dict[str, object]] = []
    for kmer, count in kmer_counts.items():
        if count <= 0:
            continue
        obs_freq = count / total
        log2_exp = sum(float(log2_bg[BASE_TO_INT[ch]]) for ch in kmer)
        exp_freq = 2.0 ** log2_exp
        log2_enrich = (math.log2(count) - log2_total) - log2_exp
        enrich_ratio = 2.0 ** log2_enrich
        records.append(
            {
                "kmer": kmer,
                "count": int(count),
                "observed_freq": obs_freq,
                "expected_freq": exp_freq,
                "enrichment_ratio": enrich_ratio,
                "log2_enrichment": log2_enrich,
            }
        )
    return records


def rank_candidate_kmers(
    enrichment_records: Sequence[dict[str, object]],
    top_n: int = 10,
    min_count: int = 1,
    sort_by: str = "count_then_enrichment",
) -> list[dict[str, object]]:
    """Rank candidate k-mers by recurrence and/or background-normalized enrichment.

    Args:
        enrichment_records: Output of ``compute_kmer_enrichment``.
        top_n: Maximum number of top candidates to return.
        min_count: Minimum observed count filter (automatically relaxed to 1 if no
            k-mer meets ``min_count``).
        sort_by: ``"count_then_enrichment"`` (default, prevents rare singletons from
            dominating long-motif discovery) or ``"enrichment"`` (pure ``log2_enrichment``).
    """
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}.")
    if sort_by not in {"count_then_enrichment", "enrichment"}:
        raise ValueError(
            f"sort_by must be 'count_then_enrichment' or 'enrichment', got {sort_by!r}."
        )

    filtered = [r for r in enrichment_records if int(r["count"]) >= min_count]
    if not filtered:
        filtered = list(enrichment_records)

    if sort_by == "enrichment":
        ranked = sorted(
            filtered,
            key=lambda r: (float(r["log2_enrichment"]), int(r["count"]), str(r["kmer"])),
            reverse=True,
        )
    else:
        ranked = sorted(
            filtered,
            key=lambda r: (int(r["count"]), float(r["log2_enrichment"]), str(r["kmer"])),
            reverse=True,
        )
    return ranked[:top_n]


def extract_kmer_consensus(ranked_kmers: Sequence[dict[str, object]]) -> str:
    """Extract the consensus motif string from ranked candidate k-mers.

    Returns the top-ranked candidate k-mer (exact k-mer baseline consensus).
    """
    if not ranked_kmers:
        raise ValueError("ranked_kmers must not be empty.")
    return str(ranked_kmers[0]["kmer"])


def localize_kmer_motif(
    sequences: Sequence[str],
    consensus_motif: str,
    sequence_ids: Sequence[str] | None = None,
    scan_reverse_complement: bool = False,
    allow_mismatch_fallback: bool = True,
) -> list[dict[str, object]]:
    """Localize a consensus k-mer in each sequence using zero-based ``[start, end)`` coordinates.

    For each sequence, checks all sliding windows of length ``k`` (and reverse complement
    if ``scan_reverse_complement=True``). Exact matches receive ``Score = 1.0``. If no exact
    match exists and ``allow_mismatch_fallback=True``, selects the window with minimum
    Hamming distance and assigns ``Score = 1.0 - (hamming_distance / k)``.
    """
    if not validate_sequence(consensus_motif, allow_n=False):
        raise ValueError(f"Invalid consensus motif: {consensus_motif!r}")
    motif = consensus_motif.upper()
    k = len(motif)

    if sequence_ids is None:
        ids = [f"SEQ_{idx:05d}" for idx in range(len(sequences))]
    else:
        if len(sequence_ids) != len(sequences):
            raise ValueError("sequence_ids length must match sequences length.")
        ids = [str(sid) for sid in sequence_ids]

    predictions: list[dict[str, object]] = []
    for sid, seq in zip(ids, sequences):
        clean = seq.upper()
        seq_len = len(clean)
        best_start = -1
        best_end = -1
        best_strand = "."
        best_subseq = ""
        best_dist = k + 1

        # Forward strand scan
        for start, end, subseq in sliding_window(clean, window_size=k, step=1):
            if "N" in subseq:
                continue
            dist = 0 if subseq == motif else hamming_distance(subseq, motif)
            if dist < best_dist:
                best_dist = dist
                best_start = start
                best_end = end
                best_strand = "+"
                best_subseq = subseq
                if best_dist == 0:
                    break

        # Reverse complement scan if enabled and no exact forward match yet
        if scan_reverse_complement and best_dist > 0:
            rc_seq = reverse_complement(clean)
            for rc_start, _, subseq in sliding_window(rc_seq, window_size=k, step=1):
                if "N" in subseq:
                    continue
                dist = 0 if subseq == motif else hamming_distance(subseq, motif)
                if dist < best_dist:
                    best_dist = dist
                    orig_start, orig_end = rc_to_forward_coords(rc_start, k, seq_len)
                    best_start = orig_start
                    best_end = orig_end
                    best_strand = "-"
                    best_subseq = subseq
                    if best_dist == 0:
                        break

        if best_dist > 0 and not allow_mismatch_fallback:
            best_start, best_end, best_strand, best_subseq = -1, -1, ".", ""
            score = 0.0
        elif best_start == -1:
            score = 0.0
        else:
            score = 1.0 - (best_dist / k)

        predictions.append(
            {
                "Sequence_ID": sid,
                "Algorithm": "K-mer",
                "Predicted_Motif": best_subseq,
                "Predicted_Start": best_start,
                "Predicted_End": best_end,
                "Motif_Length": k,
                "Score": round(float(score), 6),
                "Strand": best_strand,
                "Consensus_Motif": motif,
            }
        )

    return predictions


def run_kmer_analysis(
    sequences: Sequence[str],
    k: int,
    sequence_ids: Sequence[str] | None = None,
    background_probs: np.ndarray | Sequence[float] | None = None,
    top_n: int = 10,
    both_strands: bool = False,
    sort_by: str = "count_then_enrichment",
    allow_mismatch_fallback: bool = True,
) -> dict[str, object]:
    """Run end-to-end M1 K-mer enrichment analysis and motif localization."""
    t0 = time.perf_counter()
    _validate_k(k, sequences)

    bg = (
        compute_background_probabilities(sequences)
        if background_probs is None
        else np.asarray(background_probs, dtype=np.float64)
    )
    counts = count_kmers(sequences, k=k, both_strands=both_strands)
    enrichment = compute_kmer_enrichment(counts, background_probs=bg)
    ranked = rank_candidate_kmers(enrichment, top_n=top_n, sort_by=sort_by)
    consensus = extract_kmer_consensus(ranked)
    predictions = localize_kmer_motif(
        sequences=sequences,
        consensus_motif=consensus,
        sequence_ids=sequence_ids,
        scan_reverse_complement=both_strands,
        allow_mismatch_fallback=allow_mismatch_fallback,
    )

    runtime = time.perf_counter() - t0
    for rec in predictions:
        rec["Runtime"] = round(runtime, 6)

    return {
        "Algorithm": "K-mer",
        "Motif_Length": k,
        "Consensus_Motif": consensus,
        "Observed_Unique_Kmers": len(counts),
        "Total_Kmer_Instances": int(sum(counts.values())),
        "Background_Probs": bg,
        "Ranked_Kmers": ranked,
        "Runtime": round(runtime, 6),
        "predictions": predictions,
    }


__all__ = [
    "compute_kmer_enrichment",
    "compute_kmer_frequencies",
    "count_kmers",
    "expected_kmer_frequency",
    "extract_kmer_consensus",
    "localize_kmer_motif",
    "rank_candidate_kmers",
    "run_kmer_analysis",
]
