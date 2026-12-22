"""M4 — Expectation-Maximization for motif discovery.

E-step: compute the probability of every possible motif position in each sequence.
M-step: use those probabilities as weights when counting bases and updating the
smoothed motif matrix. The regularized objective is explained in
submission/MotifLab_Gazi_Report_EN_FINAL.pdf.
"""

from __future__ import annotations

import math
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


def logsumexp(values: np.ndarray) -> float:
    """Numerically stable log-sum-exp for a 1D array: ``log(sum(exp(values)))``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D array.")
    m = float(np.max(arr))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(arr - m))))


def em_e_step(
    encoded_fwd: Sequence[np.ndarray],
    ppm: np.ndarray,
    background_probs: np.ndarray,
    encoded_rc: Sequence[np.ndarray] | None = None,
) -> tuple[list[np.ndarray], float]:
    """Perform the OOPS EM E-step in log-space.

    Args:
        encoded_fwd: List of 1D integer-encoded forward sequences.
        ppm: Current Position Probability Matrix of shape ``(4, W)``.
        background_probs: Length-4 background nucleotide probabilities ``[A, C, G, T]``.
        encoded_rc: Optional list of 1D integer-encoded reverse-complement sequences
            (when ``both_strands=True``).

    Returns:
        Tuple ``(posteriors, obs_log_likelihood_ratio)`` where ``posteriors[n]`` is a
        1D array summing to 1.0 over all candidate windows of sequence ``n``, and
        ``obs_log_likelihood_ratio = sum_n (logsumexp(log_lr_n) - ln(M_n))``.
    """
    log_lr_matrix = np.log(ppm / background_probs[:, np.newaxis])
    posteriors: list[np.ndarray] = []
    obs_llr = 0.0

    use_rc = encoded_rc is not None and len(encoded_rc) > 0
    for idx, enc in enumerate(encoded_fwd):
        fwd_lr = score_sequence_windows_vectorized(enc, log_lr_matrix)
        if use_rc:
            assert encoded_rc is not None
            rc_lr = score_sequence_windows_vectorized(encoded_rc[idx], log_lr_matrix)
            all_lr = np.concatenate([fwd_lr, rc_lr])
        else:
            all_lr = fwd_lr

        lse = logsumexp(all_lr)
        gamma = np.exp(all_lr - lse)
        # Re-normalize defensively for exact sum == 1.0
        gamma = gamma / float(gamma.sum())
        posteriors.append(gamma)
        obs_llr += lse - math.log(all_lr.size)

    return posteriors, float(obs_llr)


def em_m_step(
    encoded_fwd: Sequence[np.ndarray],
    posteriors: Sequence[np.ndarray],
    motif_length: int,
    pseudocount: float = 1.0,
    encoded_rc: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform the OOPS EM M-step: weighted nucleotide counts -> smoothed PPM.

    Args:
        encoded_fwd: List of 1D integer-encoded forward sequences.
        posteriors: List of posterior probability vectors from ``em_e_step``.
        motif_length: Motif width ``W``.
        pseudocount: Positive Dirichlet pseudocount ``alpha``.
        encoded_rc: Optional list of integer-encoded reverse-complement sequences.

    Returns:
        Tuple ``(weighted_counts, new_ppm)`` each of shape ``(4, W)``.
    """
    weighted_counts = np.zeros((4, motif_length), dtype=np.float64)
    offsets = np.arange(motif_length, dtype=np.int64)[np.newaxis, :]
    use_rc = encoded_rc is not None and len(encoded_rc) > 0

    for idx, (enc, gamma) in enumerate(zip(encoded_fwd, posteriors)):
        m_fwd = int(enc.shape[0]) - motif_length + 1
        starts = np.arange(m_fwd, dtype=np.int64)[:, np.newaxis]
        fwd_windows = enc[starts + offsets]  # shape (m_fwd, W)
        gamma_fwd = gamma[:m_fwd]

        for base_idx in range(4):
            weighted_counts[base_idx] += np.sum(
                (fwd_windows == base_idx) * gamma_fwd[:, np.newaxis], axis=0
            )

        if use_rc:
            assert encoded_rc is not None
            rc_enc = encoded_rc[idx]
            rc_windows = rc_enc[starts + offsets]  # shape (m_fwd, W)
            gamma_rc = gamma[m_fwd:]
            for base_idx in range(4):
                weighted_counts[base_idx] += np.sum(
                    (rc_windows == base_idx) * gamma_rc[:, np.newaxis], axis=0
                )

    new_ppm = pfm_to_ppm(weighted_counts, pseudocount=pseudocount)
    return weighted_counts, new_ppm


def compute_em_objective(
    obs_log_likelihood_ratio: float,
    ppm: np.ndarray,
    pseudocount: float,
) -> float:
    """Compute the exact MAP EM objective consistent with pseudocount-smoothed M-step.

    Formula:
        ``J(PPM) = obs_log_likelihood_ratio + pseudocount * sum_{b, k} ln(PPM(b, k))``
    """
    prior_term = float(pseudocount) * float(np.sum(np.log(ppm)))
    return float(obs_log_likelihood_ratio) + prior_term


def expectation_maximization(
    sequences: Sequence[str],
    motif_length: int,
    max_iterations: int = 50,
    restarts: int = 3,
    pseudocount: float = 1.0,
    tolerance: float = 1e-4,
    seed: int = 42,
    *,
    sequence_ids: Sequence[str] | None = None,
    background_probs: np.ndarray | Sequence[float] | None = None,
    both_strands: bool = False,
) -> dict[str, object]:
    """Run OOPS Expectation-Maximization (EM) for de novo DNA motif discovery.

    Initialization uses random motif windows from the input sequences (never ground-truth
    labels) and keeps the restart with the highest regularized MAP objective.

    Args:
        sequences: Positive DNA sequences.
        motif_length: Target motif length ``W >= 1``.
        max_iterations: Maximum EM iterations per restart (default ``50``).
        restarts: Number of random restarts (default ``3``).
        pseudocount: Positive Dirichlet pseudocount ``alpha`` (default ``1.0``).
        tolerance: Convergence threshold on ``|J_t - J_{t-1}|`` (default ``1e-4``).
        seed: Random seed for reproducibility (default ``42``).
        sequence_ids: Optional identifiers matching ``sequences``.
        background_probs: Optional length-4 background nucleotide probabilities.
        both_strands: If ``True``, include reverse-complement candidate windows.

    Returns:
        Dictionary containing ``PFM`` (weighted counts), ``PPM``, ``PWM``,
        ``Consensus_Motif``, ``Objective_Score``, ``Convergence_History``, ``Seed``,
        ``Iteration_Count``, ``Converged``, ``Best_Restart``, ``Runtime``, and
        standardized ``predictions``.
    """
    t0 = time.perf_counter()

    n_seqs = len(sequences)
    if n_seqs < 1:
        raise ValueError("EM requires at least 1 sequence.")
    if isinstance(motif_length, bool) or not isinstance(motif_length, (int, np.integer)) or motif_length < 1:
        raise ValueError(f"motif_length must be an integer >= 1, got {motif_length!r}.")
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations}.")
    if restarts < 1:
        raise ValueError(f"restarts must be >= 1, got {restarts}.")
    if pseudocount <= 0.0:
        raise ValueError(f"pseudocount must be > 0 for EM, got {pseudocount}.")
    if tolerance < 0.0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}.")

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

    bg = (
        compute_background_probabilities(clean_seqs, pseudocount=1e-6)
        if background_probs is None
        else np.asarray(background_probs, dtype=np.float64)
    )
    if bg.shape != (4,) or np.any(bg <= 0.0):
        raise ValueError("background_probs must be a positive length-4 array [A, C, G, T].")
    bg = bg / bg.sum()

    enc_fwd = [integer_encode(s) for s in clean_seqs]
    rc_seqs = [reverse_complement(s) for s in clean_seqs] if both_strands else []
    enc_rc = [integer_encode(s) for s in rc_seqs] if both_strands else None
    num_fwd_windows = [L - motif_length + 1 for L in seq_lengths]

    rng = np.random.default_rng(seed)
    col_idx = np.arange(motif_length)

    best_obj = -np.inf
    best_pfm: np.ndarray | None = None
    best_ppm: np.ndarray | None = None
    best_posteriors: list[np.ndarray] = []
    best_history: list[float] = []
    best_iters = 0
    best_converged = False
    best_restart_idx = 0

    for restart_idx in range(restarts):
        # Random initialization from random windows in the input sequences
        init_pfm = np.zeros((4, motif_length), dtype=np.float64)
        for i in range(n_seqs):
            pos = int(rng.integers(0, num_fwd_windows[i]))
            if both_strands and int(rng.integers(0, 2)) == 1:
                assert enc_rc is not None
                win = enc_rc[i][pos : pos + motif_length]
            else:
                win = enc_fwd[i][pos : pos + motif_length]
            valid = win < 4
            if np.any(valid):
                init_pfm[win[valid], col_idx[valid]] += 1.0

        ppm = pfm_to_ppm(init_pfm, pseudocount=pseudocount)
        weighted_counts = init_pfm.copy()
        history: list[float] = []
        converged = False
        iters_done = 0

        # Evaluate initial objective before first M-step
        posteriors, obs_llr = em_e_step(enc_fwd, ppm, bg, encoded_rc=enc_rc)
        prev_obj = compute_em_objective(obs_llr, ppm, pseudocount)
        history.append(round(prev_obj, 6))

        for it in range(1, max_iterations + 1):
            iters_done = it
            # M-step
            weighted_counts, ppm = em_m_step(
                enc_fwd, posteriors, motif_length, pseudocount=pseudocount, encoded_rc=enc_rc
            )
            # E-step under updated PPM and compute exact consistent MAP objective
            posteriors, obs_llr = em_e_step(enc_fwd, ppm, bg, encoded_rc=enc_rc)
            curr_obj = compute_em_objective(obs_llr, ppm, pseudocount)
            history.append(round(curr_obj, 6))

            if abs(curr_obj - prev_obj) < tolerance:
                converged = True
                prev_obj = curr_obj
                break
            prev_obj = curr_obj

        if prev_obj > best_obj:
            best_obj = prev_obj
            best_pfm = weighted_counts.copy()
            best_ppm = ppm.copy()
            best_posteriors = [g.copy() for g in posteriors]
            best_history = history
            best_iters = iters_done
            best_converged = converged
            best_restart_idx = restart_idx

    assert best_pfm is not None and best_ppm is not None
    best_pwm = ppm_to_pwm(best_ppm, bg)
    consensus = ppm_to_consensus(best_ppm)
    runtime = time.perf_counter() - t0

    predictions: list[dict[str, object]] = []
    for idx, (sid, seq, gamma) in enumerate(zip(ids, clean_seqs, best_posteriors)):
        best_cand = int(np.argmax(gamma))
        best_post = float(gamma[best_cand])
        m_fwd = num_fwd_windows[idx]
        if not both_strands or best_cand < m_fwd:
            start = best_cand
            end = start + motif_length
            strand = "+"
            oriented_motif = seq[start:end]
        else:
            rc_start = best_cand - m_fwd
            start, end = rc_to_forward_coords(rc_start, motif_length, seq_lengths[idx])
            strand = "-"
            oriented_motif = reverse_complement(seq[start:end])

        win_enc = integer_encode(oriented_motif)
        valid = win_enc < 4
        win_score = float(np.sum(best_pwm[win_enc[valid], col_idx[valid]]))

        predictions.append(
            {
                "Sequence_ID": sid,
                "Algorithm": "EM",
                "Predicted_Motif": oriented_motif,
                "Predicted_Start": int(start),
                "Predicted_End": int(end),
                "Motif_Length": int(motif_length),
                "Score": round(win_score, 6),
                "Posterior_Prob": round(best_post, 6),
                "Strand": strand,
                "Consensus_Motif": consensus,
                "Runtime": round(runtime, 6),
            }
        )

    return {
        "Algorithm": "EM",
        "Motif_Length": int(motif_length),
        "Consensus_Motif": consensus,
        "PFM": best_pfm,
        "PPM": best_ppm,
        "PWM": best_pwm,
        "Background_Probs": bg,
        "Objective_Score": round(float(best_obj), 6),
        "Convergence_History": best_history,
        "Seed": int(seed),
        "Iteration_Count": int(best_iters),
        "Converged": bool(best_converged),
        "Restarts": int(restarts),
        "Best_Restart": int(best_restart_idx),
        "Runtime": round(runtime, 6),
        "predictions": predictions,
    }


__all__ = [
    "compute_em_objective",
    "em_e_step",
    "em_m_step",
    "expectation_maximization",
    "logsumexp",
]
