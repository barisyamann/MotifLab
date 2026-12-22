"""M3 — Gibbs Sampling for motif discovery (one occurrence per sequence).

Start with one motif window per sequence. At each iteration, remove one
window, build a leave-one-out PWM, score the candidate positions and sample
one new window. Save the alignment with the best objective score across restarts.
A sweep is N iterations for N sequences.
"""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from src.classical.pwm import (
    compute_background_probabilities,
    ppm_to_pwm,
    rc_to_forward_coords,
    score_sequence_windows_vectorized,
)
from src.dna_utils import integer_encode, reverse_complement, validate_sequence
from src.jaspar_loader import pfm_to_ppm, ppm_to_consensus


def validate_initial_positions(
    initial_positions: Sequence[int],
    seq_lengths: Sequence[int],
    motif_length: int,
) -> list[int]:
    """Validate externally supplied motif start positions for Gibbs Sampling.

    Raises:
        ValueError: If length mismatches, non-integer values are given, or any
            position is outside ``[0, L_n - motif_length]``.
    """
    if len(initial_positions) != len(seq_lengths):
        raise ValueError(
            f"initial_positions length ({len(initial_positions)}) must match "
            f"number of sequences ({len(seq_lengths)})."
        )

    validated: list[int] = []
    for idx, (pos, seq_len) in enumerate(zip(initial_positions, seq_lengths)):
        if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)):
            raise ValueError(
                f"initial_positions[{idx}] must be an integer, got {pos!r}."
            )
        pos_int = int(pos)
        max_start = seq_len - motif_length
        if pos_int < 0 or pos_int > max_start:
            raise ValueError(
                f"initial_positions[{idx}]={pos_int} is out of valid range [0, {max_start}] "
                f"for sequence length {seq_len} and motif_length {motif_length}."
            )
        validated.append(pos_int)
    return validated


def compute_leave_one_out_pfm(
    motif_windows_int: np.ndarray,
    exclude_idx: int,
) -> np.ndarray:
    """Build a leave-one-out ``(4, W)`` PFM excluding sequence ``exclude_idx``.

    Args:
        motif_windows_int: Integer array of shape ``(N, W)`` with entries in ``0..4``.
        exclude_idx: Row index in ``0 .. N-1`` to exclude.

    Returns:
        ``np.ndarray`` of shape ``(4, W)`` and dtype ``np.float64``.
    """
    n_seqs, width = motif_windows_int.shape
    if not (0 <= exclude_idx < n_seqs):
        raise ValueError(f"exclude_idx={exclude_idx} out of range for N={n_seqs}.")

    pfm = np.zeros((4, width), dtype=np.float64)
    col_idx = np.arange(width)
    for row_idx in range(n_seqs):
        if row_idx == exclude_idx:
            continue
        window = motif_windows_int[row_idx]
        valid = window < 4
        if np.any(valid):
            pfm[window[valid], col_idx[valid]] += 1.0
    return pfm


def scores_to_sampling_probs(log2_scores: np.ndarray) -> np.ndarray:
    """Convert log2-odds PWM window scores to normalized sampling probabilities.

    Uses base-2 exponentiation with max-shift stabilization:
        ``p_j = 2^(s_j - s_max) / sum_m 2^(s_m - s_max)``
    """
    scores = np.asarray(log2_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("log2_scores must be a non-empty 1D array.")

    max_score = float(np.max(scores))
    if not np.isfinite(max_score):
        return np.full(scores.size, 1.0 / scores.size, dtype=np.float64)

    shifted = scores - max_score
    weights = np.exp2(shifted)
    total = float(weights.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full(scores.size, 1.0 / scores.size, dtype=np.float64)
    return weights / total


def compute_gibbs_objective(
    pfm: np.ndarray,
    ppm: np.ndarray,
    background_probs: np.ndarray,
) -> float:
    """Compute the Gibbs alignment log2-odds objective score.

    Formula:
        ``Objective = sum_{b, k} PFM(b, k) * log2(PPM(b, k) / B(b))``
    """
    pwm = ppm_to_pwm(ppm, background_probs)
    return float(np.sum(pfm * pwm))


def _update_pfm_inplace(
    pfm: np.ndarray,
    window_int: np.ndarray,
    delta: float,
    col_idx: np.ndarray,
) -> None:
    """Add or subtract a single integer-encoded motif window from a ``(4, W)`` PFM."""
    valid = window_int < 4
    if np.any(valid):
        pfm[window_int[valid], col_idx[valid]] += delta


def gibbs_sampling(
    sequences: Sequence[str],
    motif_length: int,
    iterations: int = 300,
    restarts: int = 3,
    pseudocount: float = 1.0,
    seed: int = 42,
    initial_positions: Sequence[int] | None = None,
    *,
    sequence_ids: Sequence[str] | None = None,
    background_probs: np.ndarray | Sequence[float] | None = None,
    both_strands: bool = False,
) -> dict[str, object]:
    """Run standard OOPS Gibbs Sampling for de novo DNA motif discovery.

    Args:
        sequences: Positive DNA sequences (at least 2 sequences required for leave-one-out).
        motif_length: Target motif length ``W >= 1``.
        iterations: Number of single-sequence updates per restart (default ``300``).
            Note: 1 sweep = ``len(sequences)`` iterations.
        restarts: Number of independent restarts (default ``3``).
        pseudocount: Dirichlet pseudocount ``alpha > 0`` for PPM smoothing (default ``1.0``).
        seed: Random seed for reproducibility (default ``42``).
        initial_positions: Optional externally supplied zero-based start positions
            (one per sequence). Validated strictly before sampling.
        sequence_ids: Optional sequence identifiers for standardized output records.
        background_probs: Optional length-4 background probability array ``[A, C, G, T]``.
            If ``None``, estimated empirically from ``sequences``.
        both_strands: If ``True``, consider both forward (``+``) and reverse-complement (``-``)
            candidate windows (useful for unoriented biological ENCODE peaks). Reverse-strand
            candidates are reverse-complemented into the shared motif orientation when building
            the PFM.

    Returns:
        Dictionary with ``PFM``, ``PPM``, ``PWM``, ``Consensus_Motif``, ``Objective_Score``,
        ``Convergence_History``, ``Seed``, ``Iteration_Count``, ``Sweep_Count``,
        ``Best_Restart``, ``Runtime``, and standardized ``predictions``.
    """
    t0 = time.perf_counter()

    n_seqs = len(sequences)
    if n_seqs < 2:
        raise ValueError(f"Gibbs Sampling requires at least 2 sequences, got {n_seqs}.")
    if isinstance(motif_length, bool) or not isinstance(motif_length, (int, np.integer)) or motif_length < 1:
        raise ValueError(f"motif_length must be an integer >= 1, got {motif_length!r}.")
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")
    if restarts < 1:
        raise ValueError(f"restarts must be >= 1, got {restarts}.")
    if pseudocount <= 0.0:
        raise ValueError(f"pseudocount must be > 0 for Gibbs Sampling, got {pseudocount}.")

    clean_seqs: list[str] = []
    seq_lengths: list[int] = []
    for idx, seq in enumerate(sequences):
        if not validate_sequence(seq, allow_n=True):
            raise ValueError(f"Invalid DNA sequence at index {idx}: {seq!r}")
        upper = seq.upper()
        if len(upper) < motif_length:
            raise ValueError(
                f"Sequence {idx} length ({len(upper)}) < motif_length ({motif_length})."
            )
        clean_seqs.append(upper)
        seq_lengths.append(len(upper))

    if sequence_ids is None:
        ids = [f"SEQ_{idx:05d}" for idx in range(n_seqs)]
    else:
        if len(sequence_ids) != n_seqs:
            raise ValueError("sequence_ids length must match sequences length.")
        ids = [str(sid) for sid in sequence_ids]

    validated_init: list[int] | None = None
    if initial_positions is not None:
        validated_init = validate_initial_positions(initial_positions, seq_lengths, int(motif_length))

    bg = (
        compute_background_probabilities(clean_seqs, pseudocount=1e-6)
        if background_probs is None
        else np.asarray(background_probs, dtype=np.float64)
    )
    if bg.shape != (4,) or np.any(bg <= 0.0):
        raise ValueError("background_probs must be a positive length-4 array [A, C, G, T].")
    bg = bg / bg.sum()

    # Pre-encode sequences for fast vectorized scoring
    enc_fwd = [integer_encode(s) for s in clean_seqs]
    rc_seqs = [reverse_complement(s) for s in clean_seqs] if both_strands else []
    enc_rc = [integer_encode(s) for s in rc_seqs] if both_strands else []
    num_fwd_windows = [L - motif_length + 1 for L in seq_lengths]

    rng = np.random.default_rng(seed)
    col_idx = np.arange(motif_length)

    global_best_obj = -np.inf
    global_best_positions: list[int] = []
    global_best_strands: list[str] = []
    global_best_pfm: np.ndarray | None = None
    global_best_ppm: np.ndarray | None = None
    global_best_history: list[float] = []
    best_restart_idx = 0

    for restart_idx in range(restarts):
        # 1. Initialize motif start positions (and strands)
        if validated_init is not None:
            positions = list(validated_init)
            strands = ["+"] * n_seqs
        else:
            positions = [int(rng.integers(0, m)) for m in num_fwd_windows]
            strands = (
                [("+" if int(rng.integers(0, 2)) == 0 else "-") for _ in range(n_seqs)]
                if both_strands
                else ["+"] * n_seqs
            )

        # Build initial PFM in shared motif orientation
        pfm = np.zeros((4, motif_length), dtype=np.float64)
        current_windows: list[np.ndarray] = []
        for i in range(n_seqs):
            if strands[i] == "+":
                win = enc_fwd[i][positions[i] : positions[i] + motif_length]
            else:
                rc_start = seq_lengths[i] - (positions[i] + motif_length)
                win = enc_rc[i][rc_start : rc_start + motif_length]
            current_windows.append(win)
            _update_pfm_inplace(pfm, win, +1.0, col_idx)

        ppm = pfm_to_ppm(pfm, pseudocount=pseudocount)
        curr_obj = compute_gibbs_objective(pfm, ppm, bg)

        restart_best_obj = curr_obj
        restart_best_pos = list(positions)
        restart_best_strands = list(strands)
        restart_best_pfm = pfm.copy()
        restart_best_ppm = ppm.copy()
        history: list[float] = [round(curr_obj, 6)]

        # Single-sequence Gibbs updates
        for _ in range(iterations):
            # 2. Randomly select one DNA sequence
            seq_idx = int(rng.integers(0, n_seqs))

            # 3. Temporarily remove selected sequence from motif profile
            _update_pfm_inplace(pfm, current_windows[seq_idx], -1.0, col_idx)

            # 4. Build leave-one-out PPM and PWM from remaining N - 1 motifs
            ppm_loo = pfm_to_ppm(pfm, pseudocount=pseudocount)
            pwm_loo = ppm_to_pwm(ppm_loo, bg)

            # 5. Score all candidate motif windows in the selected sequence
            fwd_scores = score_sequence_windows_vectorized(enc_fwd[seq_idx], pwm_loo)
            if both_strands:
                rc_scores = score_sequence_windows_vectorized(enc_rc[seq_idx], pwm_loo)
                all_scores = np.concatenate([fwd_scores, rc_scores])
            else:
                all_scores = fwd_scores

            # 6. Convert log2-odds scores to normalized sampling probabilities
            probs = scores_to_sampling_probs(all_scores)

            # 7. Sample new motif position (and strand)
            chosen = int(rng.choice(all_scores.size, p=probs))
            m_fwd = num_fwd_windows[seq_idx]
            if not both_strands or chosen < m_fwd:
                new_pos = chosen
                new_strand = "+"
                new_win = enc_fwd[seq_idx][new_pos : new_pos + motif_length]
            else:
                rc_start = chosen - m_fwd
                new_pos, _ = rc_to_forward_coords(rc_start, motif_length, seq_lengths[seq_idx])
                new_strand = "-"
                new_win = enc_rc[seq_idx][rc_start : rc_start + motif_length]

            # 8. Update motif profile with newly sampled window
            positions[seq_idx] = new_pos
            strands[seq_idx] = new_strand
            current_windows[seq_idx] = new_win
            _update_pfm_inplace(pfm, new_win, +1.0, col_idx)

            # 9. Compute objective score and track best solution
            ppm = pfm_to_ppm(pfm, pseudocount=pseudocount)
            curr_obj = compute_gibbs_objective(pfm, ppm, bg)
            history.append(round(curr_obj, 6))

            if curr_obj > restart_best_obj:
                restart_best_obj = curr_obj
                restart_best_pos = list(positions)
                restart_best_strands = list(strands)
                restart_best_pfm = pfm.copy()
                restart_best_ppm = ppm.copy()

        if restart_best_obj > global_best_obj:
            global_best_obj = restart_best_obj
            global_best_positions = restart_best_pos
            global_best_strands = restart_best_strands
            global_best_pfm = restart_best_pfm
            global_best_ppm = restart_best_ppm
            global_best_history = history
            best_restart_idx = restart_idx

    assert global_best_pfm is not None and global_best_ppm is not None
    best_pwm = ppm_to_pwm(global_best_ppm, bg)
    consensus = ppm_to_consensus(global_best_ppm)
    runtime = time.perf_counter() - t0

    predictions: list[dict[str, object]] = []
    for idx, (sid, seq, start, strand) in enumerate(
        zip(ids, clean_seqs, global_best_positions, global_best_strands)
    ):
        end = start + motif_length
        raw_slice = seq[start:end]
        oriented_motif = raw_slice if strand == "+" else reverse_complement(raw_slice)
        win_enc = integer_encode(oriented_motif)
        valid = win_enc < 4
        win_score = float(np.sum(best_pwm[win_enc[valid], col_idx[valid]]))
        predictions.append(
            {
                "Sequence_ID": sid,
                "Algorithm": "Gibbs",
                "Predicted_Motif": oriented_motif,
                "Predicted_Start": int(start),
                "Predicted_End": int(end),
                "Motif_Length": int(motif_length),
                "Score": round(win_score, 6),
                "Strand": strand,
                "Consensus_Motif": consensus,
                "Runtime": round(runtime, 6),
            }
        )

    return {
        "Algorithm": "Gibbs",
        "Motif_Length": int(motif_length),
        "Consensus_Motif": consensus,
        "PFM": global_best_pfm,
        "PPM": global_best_ppm,
        "PWM": best_pwm,
        "Background_Probs": bg,
        "Objective_Score": round(float(global_best_obj), 6),
        "Convergence_History": global_best_history,
        "Seed": int(seed),
        "Iteration_Count": int(iterations),
        "Sweep_Count": round(iterations / n_seqs, 4),
        "Restarts": int(restarts),
        "Best_Restart": int(best_restart_idx),
        "Runtime": round(runtime, 6),
        "predictions": predictions,
    }


__all__ = [
    "compute_gibbs_objective",
    "compute_leave_one_out_pfm",
    "gibbs_sampling",
    "scores_to_sampling_probs",
    "validate_initial_positions",
]
