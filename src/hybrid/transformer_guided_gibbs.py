"""M6 — Transformer-guided Gibbs Sampling.

The Transformer predicts a probability for each possible motif start.
M6a uses these probabilities to initialize Gibbs Sampling (beta = 0).
M6b also adds beta * log2(prior probability) to the PWM score during sampling.
The shared sampling loop is used by adaptive M7 as well.
See submission/MotifLab_Gazi_Report_EN_FINAL.pdf for the equations.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.classical.gibbs import (
    _update_pfm_inplace,
    compute_gibbs_objective,
    gibbs_sampling,
    scores_to_sampling_probs,
    validate_initial_positions,
)
from src.classical.pwm import (
    compute_background_probabilities,
    ppm_to_pwm,
    rc_to_forward_coords,
    score_sequence_windows_vectorized,
)
from src.dna_utils import integer_encode, reverse_complement, validate_sequence
from src.jaspar_loader import pfm_to_ppm, ppm_to_consensus
from src.models.transformer import MotifTransformerEncoder, load_transformer_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_M6_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "M5_V10_D3_BIO" / "transformer_best.pt"


def _softmax_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    shifted = x - float(np.max(x))
    ex = np.exp(shifted)
    return ex / float(np.sum(ex))


def _log_softmax_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = float(np.max(x))
    shifted = x - m
    lse = m + float(np.log(np.sum(np.exp(shifted))))
    return x - lse


@torch.no_grad()
def extract_transformer_priors(
    sequences: Sequence[str],
    motif_length: int,
    model: MotifTransformerEncoder,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
    end_weight: float = 1.0,
    seg_weight: float = 1.0,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Run a single no-grad Transformer pass and extract valid candidate-start priors.

    Args:
        sequences: DNA sequences with lengths ``L_i >= motif_length``.
        motif_length: Target motif width ``W >= 1``.
        model: Trained ``MotifTransformerEncoder`` (e.g. ``M5_V10_D3_BIO``).
        device: Inference device (``'cpu'``, ``'mps'``, or ``'cuda'``).
        batch_size: Mini-batch size for inference.
        end_weight: Weight on valid inclusive-end log-probabilities (structured models).
        seg_weight: Weight on mean window segmentation probability.
        temperature: Softmax temperature (> 0) for converting scores to ``prior_probs``.

    Returns:
        Dict with ``prior_probs`` (list of 1D arrays, each summing to 1.0),
        ``top1_starts`` (list of int), ``window_scores`` (list of 1D arrays),
        ``seg_probs`` (ndarray ``(N, L)`` for equal lengths, list otherwise), ``presence_probs`` (ndarray ``(N,)``),
        and ``inference_runtime`` (float seconds).
    """
    if len(sequences) == 0:
        raise ValueError("sequences must be non-empty.")
    if motif_length < 1:
        raise ValueError(f"motif_length must be >= 1, got {motif_length}.")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    t0 = time.perf_counter()
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    if min(map(len, sequences)) < motif_length:
        raise ValueError("Every sequence must be at least motif_length bases long.")
    # Group equal-length sequences to avoid padding artifacts in RC and attention.
    groups: dict[int, list[int]] = {}
    for index, sequence in enumerate(sequences):
        groups.setdefault(len(sequence), []).append(index)
    if len(groups) > 1:
        rows = {}
        for indices in groups.values():
            result = extract_transformer_priors(
                [sequences[i] for i in indices], motif_length, model,
                device=device, batch_size=batch_size, end_weight=end_weight,
                seg_weight=seg_weight, temperature=temperature,
            )
            for j, i in enumerate(indices):
                rows[i] = {key: result[key][j] for key in (
                    "prior_probs", "window_scores", "top1_starts", "seg_probs", "presence_probs"
                )}
        combined = {key: [rows[i][key] for i in range(len(sequences))] for key in rows[0]}
        combined["presence_probs"] = np.asarray(combined["presence_probs"])
        combined["inference_runtime"] = time.perf_counter() - t0
        return combined

    encoded = np.stack([integer_encode(s.upper()) for s in sequences], axis=0)
    n_seqs, seq_len = encoded.shape
    if seq_len < motif_length:
        raise ValueError(f"Sequence length ({seq_len}) < motif_length ({motif_length}).")
    n_valid = seq_len - motif_length + 1

    seg_probs_all = np.zeros((n_seqs, seq_len), dtype=np.float64)
    start_logits_all: np.ndarray | None = None
    end_logits_all: np.ndarray | None = None
    presence_probs_all = np.zeros(n_seqs, dtype=np.float64)

    for b0 in range(0, n_seqs, batch_size):
        b1 = min(b0 + batch_size, n_seqs)
        tok = torch.from_numpy(encoded[b0:b1]).long().to(dev)
        out = model.forward_outputs(tok)

        seg_p = torch.sigmoid(out["seg_logits"]).detach().cpu().numpy().astype(np.float64)
        seg_probs_all[b0:b1] = seg_p

        if "start_logits" in out:
            sl = out["start_logits"].detach().cpu().numpy().astype(np.float64)
            if start_logits_all is None:
                start_logits_all = np.zeros((n_seqs, sl.shape[1]), dtype=np.float64)
            start_logits_all[b0:b1] = sl

        if "end_logits" in out:
            el = out["end_logits"].detach().cpu().numpy().astype(np.float64)
            if end_logits_all is None:
                end_logits_all = np.zeros((n_seqs, el.shape[1]), dtype=np.float64)
            end_logits_all[b0:b1] = el

        if "presence_logits" in out:
            pp = torch.sigmoid(out["presence_logits"]).detach().cpu().numpy().astype(np.float64)
            presence_probs_all[b0:b1] = pp
        elif start_logits_all is not None and start_logits_all.shape[1] == seq_len + 1:
            # V5-style no-motif class at index L
            for j in range(b1 - b0):
                p_all = _softmax_1d(start_logits_all[b0 + j])
                presence_probs_all[b0 + j] = float(1.0 - p_all[-1])
        else:
            presence_probs_all[b0:b1] = np.max(seg_p, axis=1)

    prior_probs: list[np.ndarray] = []
    window_scores: list[np.ndarray] = []
    top1_starts: list[int] = []

    kernel = np.ones(motif_length, dtype=np.float64) / float(motif_length)
    for i in range(n_seqs):
        seg_win = np.convolve(seg_probs_all[i], kernel, mode="valid")  # length n_valid
        score = seg_weight * seg_win

        if start_logits_all is not None:
            valid_start_logits = start_logits_all[i, :n_valid]
            score = score + _log_softmax_1d(valid_start_logits)

        if end_logits_all is not None and end_weight != 0.0:
            # Candidate start s has inclusive end s + W - 1 in [W-1, L-1]
            valid_end_logits = end_logits_all[i, motif_length - 1 : seq_len]
            score = score + end_weight * _log_softmax_1d(valid_end_logits)

        probs = _softmax_1d(score / temperature)
        window_scores.append(score)
        prior_probs.append(probs)
        top1_starts.append(int(np.argmax(probs)))

    return {
        "prior_probs": prior_probs,
        "window_scores": window_scores,
        "top1_starts": top1_starts,
        "seg_probs": seg_probs_all,
        "presence_probs": presence_probs_all,
        "inference_runtime": time.perf_counter() - t0,
    }


def transformer_guided_gibbs(
    sequences: Sequence[str],
    motif_length: int,
    *,
    model: MotifTransformerEncoder | None = None,
    checkpoint_path: str | Path = DEFAULT_M6_CHECKPOINT,
    device: torch.device | str = "cpu",
    iterations: int = 300,
    restarts: int = 3,
    pseudocount: float = 1.0,
    seed: int = 42,
    prior_weight: float = 0.5,
    temperature: float = 1.0,
    end_weight: float = 1.0,
    seg_weight: float = 1.0,
    sequence_ids: Sequence[str] | None = None,
    background_probs: np.ndarray | Sequence[float] | None = None,
    both_strands: bool = False,
    precomputed_priors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run M6 Hybrid Transformer-Guided Gibbs Sampling on positive DNA sequences.

    Args:
        sequences: Positive DNA sequences (at least 2 required).
        motif_length: Target motif length ``W >= 1``.
        model: Optional already-loaded ``MotifTransformerEncoder``. If ``None``,
            loaded from ``checkpoint_path``.
        checkpoint_path: Path to frozen Transformer checkpoint (default: ``M5_V10_D3_BIO``).
        device: Inference device for Transformer forward pass.
        iterations: Number of single-sequence Gibbs updates per restart.
        restarts: Number of restarts (restart 0 uses deterministic Transformer Top-1
            starts; restarts >= 1 sample starting positions from the Transformer prior).
        pseudocount: Dirichlet pseudocount ``alpha > 0`` for PPM smoothing.
        seed: Random seed for reproducibility.
        prior_weight: Weight ``beta >= 0`` on ``log2(pi_T(i, s))`` inside each Gibbs
            update step. ``0.0`` corresponds to M6a (Transformer-Initialized Gibbs);
            ``> 0.0`` corresponds to M6b (Bayesian Prior-Guided Gibbs).
        temperature: Softmax temperature for the Transformer start prior.
        end_weight: Weight on inclusive-end logits when forming the Transformer prior.
        seg_weight: Weight on mean window segmentation probability in the prior.
        sequence_ids: Optional sequence IDs.
        background_probs: Optional length-4 background nucleotide probabilities.
        both_strands: If ``True``, search both forward (``+``) and reverse-complement
            (``-``) strands (for unoriented ENCODE peaks).
        precomputed_priors: Optional output of ``extract_transformer_priors`` to avoid
            repeating Transformer inference during multi-seed or ablation runs.

    Returns:
        Standardized group-level discovery dictionary matching ``gibbs_sampling`` with
        additional ``Transformer_Inference_Runtime``, ``Gibbs_Runtime``, ``Prior_Weight``,
        ``Initial_Positions``, and ``Initial_Objective_Score`` fields.
    """
    n_seqs = len(sequences)
    if n_seqs < 2:
        raise ValueError(f"M6 requires at least 2 sequences, got {n_seqs}.")
    if isinstance(motif_length, bool) or not isinstance(motif_length, (int, np.integer)) or motif_length < 1:
        raise ValueError(f"motif_length must be an integer >= 1, got {motif_length!r}.")
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}.")
    if restarts < 1:
        raise ValueError(f"restarts must be >= 1, got {restarts}.")
    if pseudocount <= 0.0:
        raise ValueError(f"pseudocount must be > 0, got {pseudocount}.")
    if prior_weight < 0.0:
        raise ValueError(f"prior_weight must be >= 0, got {prior_weight}.")

    clean_seqs: list[str] = []
    seq_lengths: list[int] = []
    for idx, seq in enumerate(sequences):
        if not validate_sequence(seq, allow_n=True):
            raise ValueError(f"Invalid DNA sequence at index {idx}: {seq!r}")
        upper = seq.upper()
        if len(upper) < motif_length:
            raise ValueError(f"Sequence {idx} length ({len(upper)}) < motif_length ({motif_length}).")
        clean_seqs.append(upper)
        seq_lengths.append(len(upper))

    if sequence_ids is None:
        ids = [f"SEQ_{idx:05d}" for idx in range(n_seqs)]
    else:
        if len(sequence_ids) != n_seqs:
            raise ValueError("sequence_ids length must match sequences length.")
        ids = [str(sid) for sid in sequence_ids]

    # Step 1: Extract (or reuse) Transformer positional priors
    if precomputed_priors is not None:
        priors = precomputed_priors
        t_infer = float(priors.get("inference_runtime", 0.0))
    else:
        if model is None:
            model, _ = load_transformer_checkpoint(checkpoint_path, device=device)
        priors = extract_transformer_priors(
            clean_seqs,
            motif_length,
            model,
            device=device,
            end_weight=end_weight,
            seg_weight=seg_weight,
            temperature=temperature,
        )
        t_infer = float(priors["inference_runtime"])

    prior_probs: list[np.ndarray] = priors["prior_probs"]
    top1_starts: list[int] = validate_initial_positions(priors["top1_starts"], seq_lengths, int(motif_length))
    # Step 2: Run Transformer-Guided Gibbs Sampling
    t_gibbs0 = time.perf_counter()

    # Fast path for pure init-only single-restart when prior_weight == 0.0 and restarts == 1
    if prior_weight == 0.0 and restarts == 1:
        res = gibbs_sampling(
            clean_seqs,
            motif_length,
            iterations=iterations,
            restarts=1,
            pseudocount=pseudocount,
            seed=seed,
            initial_positions=top1_starts,
            sequence_ids=ids,
            background_probs=background_probs,
            both_strands=both_strands,
        )
        t_gibbs = time.perf_counter() - t_gibbs0
        total_rt = t_infer + t_gibbs
        for rec in res["predictions"]:
            rec["Algorithm"] = "M6_Transformer_Guided_Gibbs"
            rec["Runtime"] = round(total_rt, 6)
        res["Algorithm"] = "M6_Transformer_Guided_Gibbs"
        res["Runtime"] = round(total_rt, 6)
        res["Transformer_Inference_Runtime"] = round(t_infer, 6)
        res["Gibbs_Runtime"] = round(t_gibbs, 6)
        res["Prior_Weight"] = 0.0
        res["Initial_Positions"] = list(top1_starts)
        res["Initial_Objective_Score"] = float(res["Convergence_History"][0])
        return res

    result = _sample_guided_positions(
        clean_seqs, motif_length, ids, prior_probs, top1_starts,
        beta_at_iteration=lambda iteration: prior_weight,
        algorithm_name="M6_Transformer_Guided_Gibbs",
        iterations=iterations, restarts=restarts, pseudocount=pseudocount,
        seed=seed, background_probs=background_probs,
        both_strands=both_strands, t_infer=t_infer,
    )
    result["Prior_Weight"] = float(prior_weight)
    return result


def _sample_guided_positions(
    clean_seqs, motif_length, ids, prior_probs, top1_starts,
    *, beta_at_iteration, algorithm_name, iterations, restarts,
    pseudocount, seed, background_probs, both_strands, t_infer,
):
    """Shared M6/M7 Gibbs loop. M6 supplies constant beta; M7 supplies adaptive beta."""
    t_gibbs0 = time.perf_counter()
    n_seqs = len(clean_seqs)
    seq_lengths = [len(seq) for seq in clean_seqs]
    log2_priors = [np.log2(np.maximum(p, 1e-12)) for p in prior_probs]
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
    restart0_init_obj = 0.0

    for restart_idx in range(restarts):
        if restart_idx == 0:
            positions = list(top1_starts)
        else:
            positions = [
                int(rng.choice(num_fwd_windows[i], p=prior_probs[i]))
                for i in range(n_seqs)
            ]
        # The first restart uses neural top-1 positions on the forward strand.
        # Later restarts sample positions and (if enabled) orientations.
        strands = ["+"] * n_seqs
        if both_strands and restart_idx > 0:
            strands = ["+" if rng.integers(0, 2) == 0 else "-" for _ in range(n_seqs)]

        # Build the starting frequency matrix from the selected windows.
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
        if restart_idx == 0:
            restart0_init_obj = curr_obj

        restart_best_obj = curr_obj
        restart_best_pos = list(positions)
        restart_best_strands = list(strands)
        restart_best_pfm = pfm.copy()
        restart_best_ppm = ppm.copy()
        history: list[float] = [round(curr_obj, 6)]

        for iteration in range(iterations):
            beta = beta_at_iteration(iteration)
            # Remove one sequence before learning its leave-one-out PWM.
            seq_idx = int(rng.integers(0, n_seqs))
            _update_pfm_inplace(pfm, current_windows[seq_idx], -1.0, col_idx)

            loo_ppm = pfm_to_ppm(pfm, pseudocount=pseudocount)
            loo_pwm = ppm_to_pwm(loo_ppm, bg)

            fwd_scores = score_sequence_windows_vectorized(enc_fwd[seq_idx], loo_pwm)
            if beta > 0.0:
                fwd_scores = fwd_scores + beta * log2_priors[seq_idx]

            if both_strands:
                rc_scores = score_sequence_windows_vectorized(enc_rc[seq_idx], loo_pwm)
                if beta > 0.0:
                    # rc_start k corresponds to forward start (L - W - k), so reverse log2_priors
                    rc_scores = rc_scores + beta * log2_priors[seq_idx][::-1]
                all_scores = np.concatenate([fwd_scores, rc_scores])
            else:
                all_scores = fwd_scores

            # Sample the new location from PWM + neural prior scores.
            probs = scores_to_sampling_probs(all_scores)
            choice = int(rng.choice(probs.size, p=probs))

            m_fwd = num_fwd_windows[seq_idx]
            if choice < m_fwd:
                new_pos = choice
                new_strand = "+"
                new_win = enc_fwd[seq_idx][new_pos : new_pos + motif_length]
            else:
                rc_start = choice - m_fwd
                new_pos, _ = rc_to_forward_coords(rc_start, motif_length, seq_lengths[seq_idx])
                new_strand = "-"
                new_win = enc_rc[seq_idx][rc_start : rc_start + motif_length]

            positions[seq_idx] = new_pos
            strands[seq_idx] = new_strand
            current_windows[seq_idx] = new_win
            _update_pfm_inplace(pfm, new_win, +1.0, col_idx)

            full_ppm = pfm_to_ppm(pfm, pseudocount=pseudocount)
            curr_obj = compute_gibbs_objective(pfm, full_ppm, bg)
            history.append(round(curr_obj, 6))

            if curr_obj > restart_best_obj:
                restart_best_obj = curr_obj
                restart_best_pos = list(positions)
                restart_best_strands = list(strands)
                restart_best_pfm = pfm.copy()
                restart_best_ppm = full_ppm.copy()

        if restart_best_obj > global_best_obj:
            global_best_obj = restart_best_obj
            global_best_positions = restart_best_pos
            global_best_strands = restart_best_strands
            global_best_pfm = restart_best_pfm
            global_best_ppm = restart_best_ppm
            global_best_history = history
            best_restart_idx = restart_idx

    assert global_best_pfm is not None and global_best_ppm is not None
    final_pwm = ppm_to_pwm(global_best_ppm, bg)
    consensus = ppm_to_consensus(global_best_ppm)
    t_gibbs = time.perf_counter() - t_gibbs0
    total_runtime = t_infer + t_gibbs

    predictions: list[dict[str, Any]] = []
    for i in range(n_seqs):
        start = global_best_positions[i]
        end = start + motif_length
        strand = global_best_strands[i]
        if strand == "+":
            motif = clean_seqs[i][start:end]
            win_int = enc_fwd[i][start:end]
        else:
            rc_start = seq_lengths[i] - end
            motif = rc_seqs[i][rc_start : rc_start + motif_length]
            win_int = enc_rc[i][rc_start : rc_start + motif_length]
        valid = win_int < 4
        seq_score = float(np.sum(final_pwm[win_int[valid], col_idx[valid]])) if np.any(valid) else 0.0
        predictions.append(
            {
                "Sequence_ID": ids[i],
                "Algorithm": algorithm_name,
                "Predicted_Motif": motif,
                "Predicted_Start": int(start),
                "Predicted_End": int(end),
                "Motif_Length": int(motif_length),
                "Score": round(seq_score, 6),
                "Strand": strand,
                "Consensus_Motif": consensus,
                "Runtime": round(total_runtime, 6),
            }
        )

    return {
        "Algorithm": algorithm_name,
        "PFM": global_best_pfm,
        "PPM": global_best_ppm,
        "PWM": final_pwm,
        "Consensus_Motif": consensus,
        "Objective_Score": round(global_best_obj, 6),
        "Initial_Objective_Score": round(restart0_init_obj, 6),
        "Convergence_History": global_best_history,
        "Seed": int(seed),
        "Iteration_Count": int(iterations),
        "Sweep_Count": round(iterations / n_seqs, 4),
        "Restarts": int(restarts),
        "Best_Restart": int(best_restart_idx),
        "Initial_Positions": list(top1_starts),
        "Runtime": round(total_runtime, 6),
        "Transformer_Inference_Runtime": round(t_infer, 6),
        "Gibbs_Runtime": round(t_gibbs, 6),
        "Background_Probs": bg,
        "predictions": predictions,
    }
