"""M2 — Position Weight Matrix (PWM).

PFM counts bases at each motif position. PPM converts counts to probabilities.
PWM is log2(PPM / background), and a DNA window's score is the sum of its
column scores. Reverse-complement hits use the original sequence coordinates.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from src.dna_utils import BASE_TO_INT, integer_encode, reverse_complement, validate_sequence
from src.jaspar_loader import (
    BASES,
    compute_information_content,
    pfm_to_ppm,
    ppm_to_consensus,
)


def compute_background_probabilities(
    sequences: Sequence[str] | None = None,
    pseudocount: float = 0.0,
) -> np.ndarray:
    """Estimate 0th-order background nucleotide probabilities ``[P(A), P(C), P(G), P(T)]``.

    Mathematical purpose:
        Computes empirical base frequencies across a sequence set (ignoring ambiguous ``N``)
        with optional additive pseudocount. When ``sequences`` is ``None``, returns the
        uniform distribution ``[0.25, 0.25, 0.25, 0.25]``.

    Args:
        sequences: Collection of DNA sequences, or ``None`` for uniform background.
        pseudocount: Non-negative smoothing pseudocount added to each of the 4 base counts.

    Returns:
        ``np.ndarray`` of shape ``(4,)`` and dtype ``np.float64`` summing to 1.0.
    """
    if pseudocount < 0:
        raise ValueError(f"pseudocount must be >= 0, got {pseudocount}.")
    if sequences is None:
        return np.full(4, 0.25, dtype=np.float64)
    if len(sequences) == 0:
        raise ValueError("sequences must not be empty when estimating background probabilities.")

    counts = np.zeros(4, dtype=np.float64)
    for seq in sequences:
        if not validate_sequence(seq, allow_n=True):
            raise ValueError(f"Invalid DNA sequence in background estimation: {seq!r}")
        upper = seq.upper()
        counts[0] += upper.count("A")
        counts[1] += upper.count("C")
        counts[2] += upper.count("G")
        counts[3] += upper.count("T")

    smoothed = counts + float(pseudocount)
    total = float(smoothed.sum())
    if total <= 0.0:
        raise ValueError("No canonical A/C/G/T bases found to estimate background probabilities.")
    return smoothed / total


def build_pfm(motif_sequences: Sequence[str]) -> np.ndarray:
    """Construct a Position Frequency Matrix (PFM) of shape ``(4, W)`` from aligned motifs.

    Args:
        motif_sequences: Non-empty sequence of equal-length DNA motif strings over ``{A,C,G,T}``.

    Returns:
        ``np.ndarray`` of shape ``(4, W)`` and dtype ``np.float64`` ordered ``[A, C, G, T]``.
    """
    if len(motif_sequences) == 0:
        raise ValueError("motif_sequences must not be empty.")

    width = len(motif_sequences[0])
    if width < 1:
        raise ValueError("Motif length must be >= 1.")

    pfm = np.zeros((4, width), dtype=np.float64)
    for seq in motif_sequences:
        if len(seq) != width:
            raise ValueError(
                f"All motif instances must have equal length ({width}), got {len(seq)}."
            )
        if not validate_sequence(seq, allow_n=False):
            raise ValueError(f"Invalid motif sequence (only A/C/G/T allowed): {seq!r}")
        encoded = integer_encode(seq)
        pfm[encoded, np.arange(width)] += 1.0
    return pfm


def build_ppm(
    motif_sequences: Sequence[str],
    pseudocount: float = 0.5,
) -> np.ndarray:
    """Build a Position Probability Matrix (PPM) from aligned motif sequences.

    Reuses ``src.jaspar_loader.pfm_to_ppm`` to guarantee consistent smoothing and
    column normalization: ``PPM(b, i) = (Count(b, i) + alpha) / (Total(i) + 4 * alpha)``.
    """
    pfm = build_pfm(motif_sequences)
    return pfm_to_ppm(pfm, pseudocount=pseudocount)


def ppm_to_pwm(
    ppm: np.ndarray,
    background: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Convert a Position Probability Matrix (PPM) to a log2-odds PWM / PSSM.

    Formula:
        ``PWM(b, i) = log2(PPM(b, i) / Background(b))``

    Args:
        ppm: Array of shape ``(4, W)`` with strictly positive entries and columns summing to 1.
        background: Length-4 array ``[P(A), P(C), P(G), P(T)]``. Defaults to uniform 0.25.

    Returns:
        ``np.ndarray`` of shape ``(4, W)`` and dtype ``np.float64``.
    """
    ppm_arr = np.asarray(ppm, dtype=np.float64)
    if ppm_arr.ndim != 2 or ppm_arr.shape[0] != 4 or ppm_arr.shape[1] < 1:
        raise ValueError(f"PPM must have shape (4, W) with W >= 1, got {ppm_arr.shape}.")
    if np.any(ppm_arr <= 0.0):
        raise ValueError("PPM entries must be strictly > 0 for log2-odds PWM computation.")

    if background is None:
        bg = np.full(4, 0.25, dtype=np.float64)
    else:
        bg = np.asarray(background, dtype=np.float64)
        if bg.shape != (4,):
            raise ValueError(f"background must have shape (4,), got {bg.shape}.")
        if np.any(bg <= 0.0):
            raise ValueError("All background nucleotide probabilities must be strictly > 0.")
        bg = bg / bg.sum()

    return np.log2(ppm_arr / bg[:, np.newaxis])


def reverse_complement_pwm(pwm: np.ndarray) -> np.ndarray:
    """Return the reverse-complement equivalent of a ``(4, W)`` PWM matrix.

    Since row ordering is ``[A, C, G, T]``, Watson-Crick complementing reverses axis 0
    (``A<->T``, ``C<->G``) and reversing the motif reverses axis 1.
    """
    arr = np.asarray(pwm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4 or arr.shape[1] < 1:
        raise ValueError(f"PWM must have shape (4, W), got {arr.shape}.")
    return arr[::-1, ::-1].copy()


def rc_to_forward_coords(
    rc_start: int,
    motif_length: int,
    seq_length: int,
) -> tuple[int, int]:
    """Map a reverse-complement motif start index back to original ``[start, end)`` coordinates.

    If a motif of length ``W`` starts at index ``rc_start`` on ``reverse_complement(seq)``
    of length ``L``, its span on the original forward sequence is:
        ``orig_start = L - (rc_start + W)``, ``orig_end = orig_start + W``.
    """
    if motif_length < 1 or seq_length < motif_length:
        raise ValueError(
            f"Invalid motif_length={motif_length} for seq_length={seq_length}."
        )
    if rc_start < 0 or rc_start + motif_length > seq_length:
        raise ValueError(
            f"rc_start={rc_start} out of range for motif_length={motif_length}, seq_length={seq_length}."
        )
    orig_start = seq_length - (rc_start + motif_length)
    return orig_start, orig_start + motif_length


def score_window(window: str, pwm: np.ndarray) -> float:
    """Compute the log2-odds PWM score of a single DNA window of length ``W``.

    Ambiguous ``N`` nucleotides contribute ``0.0`` (neutral log-odds).
    """
    pwm_arr = np.asarray(pwm, dtype=np.float64)
    width = pwm_arr.shape[1]
    if len(window) != width:
        raise ValueError(f"Window length ({len(window)}) must match PWM width ({width}).")
    if not validate_sequence(window, allow_n=True):
        raise ValueError(f"Invalid DNA window: {window!r}")

    score = 0.0
    for pos, base in enumerate(window.upper()):
        idx = BASE_TO_INT[base]
        if idx < 4:
            score += float(pwm_arr[idx, pos])
    return score


def score_sequence_windows_vectorized(
    encoded_seq: np.ndarray,
    pwm: np.ndarray,
) -> np.ndarray:
    """Vectorized PWM sliding-window scoring for an integer-encoded sequence.

    Args:
        encoded_seq: 1D integer array of shape ``(L,)`` with values in ``0..4`` (``4 == N``).
        pwm: Array of shape ``(4, W)``.

    Returns:
        1D ``np.float64`` array of shape ``(L - W + 1,)`` containing ``Window_Score``
        at each zero-based start index.
    """
    seq_len = int(encoded_seq.shape[0])
    width = int(pwm.shape[1])
    if width > seq_len:
        return np.empty(0, dtype=np.float64)

    num_windows = seq_len - width + 1
    # Pad PWM with a 5th zero row for ambiguous 'N' (code 4)
    pwm_padded = np.vstack([pwm, np.zeros((1, width), dtype=np.float64)])
    offsets = np.arange(width, dtype=np.int64)[np.newaxis, :]
    starts = np.arange(num_windows, dtype=np.int64)[:, np.newaxis]
    window_indices = encoded_seq[starts + offsets]  # shape (num_windows, W)
    pos_indices = np.broadcast_to(offsets, window_indices.shape)
    return pwm_padded[window_indices, pos_indices].sum(axis=1)


def scan_sequence_pwm(
    seq: str,
    pwm: np.ndarray,
    scan_reverse_complement: bool = True,
) -> dict[str, object]:
    """Scan a DNA sequence with a PWM on forward (``+``) and optionally reverse (``-``) strands.

    Returns:
        Dictionary with ``forward_scores``, ``reverse_scores`` (or ``None``),
        ``best_start``, ``best_end``, ``best_score``, ``best_strand``, and
        ``best_motif`` (oriented in the motif's 5'->3' direction).
    """
    if not validate_sequence(seq, allow_n=True):
        raise ValueError(f"Invalid DNA sequence: {seq!r}")
    pwm_arr = np.asarray(pwm, dtype=np.float64)
    if pwm_arr.ndim != 2 or pwm_arr.shape[0] != 4 or pwm_arr.shape[1] < 1:
        raise ValueError(f"PWM must have shape (4, W), got {pwm_arr.shape}.")

    clean = seq.upper()
    width = int(pwm_arr.shape[1])
    seq_len = len(clean)
    if width > seq_len:
        raise ValueError(f"Motif width ({width}) exceeds sequence length ({seq_len}).")

    enc_fwd = integer_encode(clean)
    fwd_scores = score_sequence_windows_vectorized(enc_fwd, pwm_arr)
    best_fwd_idx = int(np.argmax(fwd_scores))
    best_fwd_score = float(fwd_scores[best_fwd_idx])

    best_start = best_fwd_idx
    best_end = best_fwd_idx + width
    best_score = best_fwd_score
    best_strand = "+"
    best_motif = clean[best_start:best_end]
    rev_scores: np.ndarray | None = None

    if scan_reverse_complement:
        rc_seq = reverse_complement(clean)
        enc_rc = integer_encode(rc_seq)
        rc_raw_scores = score_sequence_windows_vectorized(enc_rc, pwm_arr)
        # Map rc_start -> orig_start = L - (rc_start + W), so reversing gives forward-indexed scores
        rev_scores = rc_raw_scores[::-1].copy()
        best_rc_idx = int(np.argmax(rc_raw_scores))
        best_rc_score = float(rc_raw_scores[best_rc_idx])

        if best_rc_score > best_fwd_score:
            orig_start, orig_end = rc_to_forward_coords(best_rc_idx, width, seq_len)
            best_start = orig_start
            best_end = orig_end
            best_score = best_rc_score
            best_strand = "-"
            best_motif = rc_seq[best_rc_idx : best_rc_idx + width]

    return {
        "forward_scores": fwd_scores,
        "reverse_scores": rev_scores,
        "best_start": best_start,
        "best_end": best_end,
        "best_score": best_score,
        "best_strand": best_strand,
        "best_motif": best_motif,
    }


def calibrate_pwm_threshold(
    val_sequences: Sequence[str],
    val_labels: Sequence[bool | int],
    pwm: np.ndarray,
    scan_reverse_complement: bool = True,
) -> dict[str, float]:
    """Calibrate a PWM detection threshold strictly on labeled validation sequences.

    Selects the score threshold maximizing F1-score on validation positive vs. negative
    sequences (with ties broken by balanced accuracy). Never uses test or ENCODE labels.
    """
    if len(val_sequences) == 0 or len(val_sequences) != len(val_labels):
        raise ValueError("val_sequences and val_labels must be non-empty and of equal length.")

    labels = np.asarray([bool(y) for y in val_labels], dtype=bool)
    if not (np.any(labels) and np.any(~labels)):
        raise ValueError("Validation set must contain both positive and negative examples.")

    scores = np.array(
        [
            float(scan_sequence_pwm(seq, pwm, scan_reverse_complement=scan_reverse_complement)["best_score"])
            for seq in val_sequences
        ],
        dtype=np.float64,
    )

    # Shared F1-maximizing threshold search (identical candidate set & tie-breaking),
    # imported lazily to avoid a circular import with src.evaluation.
    from src.evaluation import select_threshold_by_f1

    best = select_threshold_by_f1(scores, labels)
    return {
        "threshold": round(best["threshold"], 6),
        "val_f1": round(best["f1"], 6),
        "val_precision": round(best["precision"], 6),
        "val_recall": round(best["recall"], 6),
        "val_balanced_accuracy": round(best["balanced_accuracy"], 6),
    }


def detect_motifs_pwm(
    sequences: Sequence[str],
    pwm: np.ndarray,
    sequence_ids: Sequence[str] | None = None,
    threshold: float | None = None,
    scan_reverse_complement: bool = True,
    consensus_motif: str | None = None,
) -> dict[str, object]:
    """Scan a batch of DNA sequences with a PWM and return standardized predictions.

    Args:
        sequences: DNA sequences to scan.
        pwm: Position Weight Matrix of shape ``(4, W)``.
        sequence_ids: Optional identifiers matching ``sequences``.
        threshold: Optional detection threshold. If provided and a sequence's best
            window score is below ``threshold``, ``Predicted_Start`` and ``Predicted_End``
            are set to ``-1`` (no hit) while preserving ``Score``.
        scan_reverse_complement: Whether to scan both ``+`` and ``-`` strands.
        consensus_motif: Optional consensus motif string (computed from ``pwm`` if omitted).

    Returns:
        Dictionary containing ``predictions`` (list of standardized dicts),
        ``Consensus_Motif``, ``PWM``, ``Threshold``, and ``Runtime``.
    """
    t0 = time.perf_counter()
    pwm_arr = np.asarray(pwm, dtype=np.float64)
    width = int(pwm_arr.shape[1])
    consensus = consensus_motif if consensus_motif is not None else ppm_to_consensus(pwm_arr)

    if sequence_ids is None:
        ids = [f"SEQ_{idx:05d}" for idx in range(len(sequences))]
    else:
        if len(sequence_ids) != len(sequences):
            raise ValueError("sequence_ids length must match sequences length.")
        ids = [str(sid) for sid in sequence_ids]

    predictions: list[dict[str, object]] = []
    for sid, seq in zip(ids, sequences):
        scan = scan_sequence_pwm(seq, pwm_arr, scan_reverse_complement=scan_reverse_complement)
        best_score = float(scan["best_score"])
        detected = threshold is None or best_score >= threshold
        predictions.append(
            {
                "Sequence_ID": sid,
                "Algorithm": "PWM",
                "Predicted_Motif": str(scan["best_motif"]) if detected else "",
                "Predicted_Start": int(scan["best_start"]) if detected else -1,
                "Predicted_End": int(scan["best_end"]) if detected else -1,
                "Motif_Length": width,
                "Score": round(best_score, 6),
                "Strand": str(scan["best_strand"]) if detected else ".",
                "Consensus_Motif": consensus,
                "Above_Threshold": bool(detected),
            }
        )

    runtime = time.perf_counter() - t0
    for rec in predictions:
        rec["Runtime"] = round(runtime, 6)

    return {
        "Algorithm": "PWM",
        "Consensus_Motif": consensus,
        "Motif_Length": width,
        "PWM": pwm_arr,
        "Threshold": threshold,
        "Runtime": round(runtime, 6),
        "predictions": predictions,
    }


__all__ = [
    "BASES",
    "build_pfm",
    "build_ppm",
    "calibrate_pwm_threshold",
    "compute_background_probabilities",
    "compute_information_content",
    "detect_motifs_pwm",
    "pfm_to_ppm",
    "ppm_to_consensus",
    "ppm_to_pwm",
    "rc_to_forward_coords",
    "reverse_complement_pwm",
    "scan_sequence_pwm",
    "score_sequence_windows_vectorized",
    "score_window",
]
