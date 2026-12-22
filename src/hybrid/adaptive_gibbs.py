"""M7 — Adaptive Transformer-guided Gibbs Sampling.

Confidence combines motif-presence probability with prior sharpness (entropy).
The confidence controls beta, the neural-prior weight. Beta is gradually
annealed during sampling. The Gibbs loop is shared with M6.
The experimental results and limits are in submission/MotifLab_Gazi_Report_EN_FINAL.pdf.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.classical.gibbs import validate_initial_positions
from src.dna_utils import validate_sequence
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    _sample_guided_positions,
    extract_transformer_priors,
)
from src.models.transformer import MotifTransformerEncoder, load_transformer_checkpoint


def compute_group_prior_confidence(
    prior_probs: Sequence[np.ndarray],
    presence_probs: np.ndarray,
) -> dict[str, float]:
    """Compute unsupervised group-level Transformer confidence in [0, 1]."""
    mean_presence = float(np.mean(presence_probs))
    normalized_entropies = []
    for p in prior_probs:
        probabilities = np.asarray(p, dtype=np.float64)
        n_pos = probabilities.size
        if n_pos <= 1:
            normalized_entropies.append(0.0)
            continue
        safe_probabilities = np.maximum(probabilities, 1e-15)
        entropy = -float(np.sum(probabilities * np.log(safe_probabilities)))
        normalized_entropies.append(entropy / math.log(n_pos))
    sharpness = float(np.clip(1.0 - float(np.mean(normalized_entropies)), 0.0, 1.0))
    confidence = float(np.clip(mean_presence * sharpness, 0.0, 1.0))
    return {
        "mean_presence_prob": round(mean_presence, 6),
        "mean_prior_sharpness": round(sharpness, 6),
        "group_confidence": round(confidence, 6),
    }


def adaptive_beta_schedule(
    t: int,
    total_iterations: int,
    group_confidence: float,
    *,
    beta_max: float = 1.0,
    c_low: float = 0.65,
    c_high: float = 0.86,
    anneal_rate: float = 3.0,
) -> float:
    """Compute adaptive prior weight beta(t) for iteration t."""
    if not (0.0 <= c_low < c_high <= 1.0):
        raise ValueError("Confidence thresholds must satisfy 0 <= c_low < c_high <= 1.")
    if group_confidence <= c_low:
        return 0.0
    # Interpolate between the low and high confidence thresholds.
    confidence_fraction = (group_confidence - c_low) / max(c_high - c_low, 1e-6)
    confidence_fraction = min(1.0, max(0.0, confidence_fraction))
    beta_init = beta_max * confidence_fraction
    beta_floor = beta_max * (confidence_fraction ** 2)
    progress = float(t) / max(float(total_iterations), 1.0)
    return float(beta_floor + (beta_init - beta_floor) * math.exp(-anneal_rate * progress))


def adaptive_transformer_guided_gibbs(
    sequences: Sequence[str],
    motif_length: int,
    *,
    model: MotifTransformerEncoder | None = None,
    checkpoint_path: str | Path = DEFAULT_M6_CHECKPOINT,
    device: torch.device | str = "cpu",
    iterations: int = 600,
    restarts: int = 3,
    pseudocount: float = 1.0,
    seed: int = 42,
    beta_max: float = 1.0,
    c_low: float = 0.65,
    c_high: float = 0.86,
    anneal_rate: float = 3.0,
    sequence_ids: Sequence[str] | None = None,
    background_probs: np.ndarray | Sequence[float] | None = None,
    both_strands: bool = False,
    precomputed_priors: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run M7 Adaptive Transformer-Guided Gibbs Sampling."""
    n_seqs = len(sequences)
    if n_seqs < 2:
        raise ValueError(f"M7 requires at least 2 sequences, got {n_seqs}.")
    if isinstance(motif_length, bool) or not isinstance(motif_length, (int, np.integer)) or motif_length < 1:
        raise ValueError(f"motif_length must be >= 1, got {motif_length!r}.")
    if iterations < 1 or restarts < 1 or pseudocount <= 0.0 or beta_max < 0.0:
        raise ValueError("Invalid M7 sampling hyperparameters.")

    clean_seqs: list[str] = []
    seq_lengths: list[int] = []
    for idx, seq in enumerate(sequences):
        if not validate_sequence(seq, allow_n=True):
            raise ValueError(f"Invalid DNA sequence at index {idx}.")
        upper = seq.upper()
        if len(upper) < motif_length:
            raise ValueError(f"Sequence {idx} shorter than motif_length {motif_length}.")
        clean_seqs.append(upper)
        seq_lengths.append(len(upper))

    ids = [f"SEQ_{i:05d}" for i in range(n_seqs)] if sequence_ids is None else [str(s) for s in sequence_ids]

    if precomputed_priors is not None:
        priors = precomputed_priors
        t_infer = float(priors.get("inference_runtime", 0.0))
    else:
        if model is None:
            model, _ = load_transformer_checkpoint(checkpoint_path, device=device)
        priors = extract_transformer_priors(clean_seqs, motif_length, model, device=device)
        t_infer = float(priors["inference_runtime"])

    prior_probs: list[np.ndarray] = priors["prior_probs"]
    top1_starts = validate_initial_positions(priors["top1_starts"], seq_lengths, int(motif_length))

    conf = compute_group_prior_confidence(prior_probs, priors["presence_probs"])
    c_group = conf["group_confidence"]

    # M7 differs from M6 in the weight of the neural prior at each iteration.
    def beta_at_iteration(iteration):
        return adaptive_beta_schedule(
            iteration, iterations, c_group,
            beta_max=beta_max, c_low=c_low, c_high=c_high,
            anneal_rate=anneal_rate,
        )

    result = _sample_guided_positions(
        clean_seqs, motif_length, ids, prior_probs, top1_starts,
        beta_at_iteration=beta_at_iteration,
        algorithm_name="M7_Adaptive_Transformer_Gibbs",
        iterations=iterations, restarts=restarts, pseudocount=pseudocount,
        seed=seed, background_probs=background_probs,
        both_strands=both_strands, t_infer=t_infer,
    )
    result["Group_Confidence"] = conf
    result["Beta_Start"] = round(beta_at_iteration(0), 4)
    result["Beta_End"] = round(beta_at_iteration(iterations), 4)
    # Keep the public M7 result fields the same as the original implementation.
    for key in ("Initial_Objective_Score", "Initial_Positions", "Background_Probs"):
        result.pop(key)
    return result
