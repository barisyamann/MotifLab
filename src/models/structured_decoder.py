"""Phase F — Structured Interval Decoder & Differentiable Consistency Loss (M5_V9 / M5_V10).

Uses zero-based, end-exclusive coordinates ``[start, end)`` throughout.
The model's end head predicts the inclusive last-base index ``last_base = end - 1``
in ``0 .. L - 1``, which maps explicitly to ``end = last_base + 1`` in ``1 .. L``
(representing end coordinate ``128`` cleanly).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.config import SEQUENCE_LENGTH

DEFAULT_ALLOWED_LENGTHS = (6, 15, 21)


def enumerate_candidate_intervals(
    seq_length: int = SEQUENCE_LENGTH,
    allowed_lengths: Sequence[int] = DEFAULT_ALLOWED_LENGTHS,
) -> list[tuple[int, int, int]]:
    """Return all valid ``(start, end, length)`` tuples within ``[0, seq_length]``."""
    intervals: list[tuple[int, int, int]] = []
    for w in allowed_lengths:
        if w < 1 or w > seq_length:
            raise ValueError(f"Invalid motif length {w} for seq_length={seq_length}.")
        for s in range(0, seq_length - w + 1):
            intervals.append((s, s + w, int(w)))
    return intervals


def build_interval_indicator_matrix(
    seq_length: int = SEQUENCE_LENGTH,
    allowed_lengths: Sequence[int] = DEFAULT_ALLOWED_LENGTHS,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute candidate interval tensors for fast vectorized consistency loss.

    Returns:
        Tuple ``(starts, last_bases, indicator)`` where:
            - ``starts``: ``(C,)`` long tensor of start indices ``s``
            - ``last_bases``: ``(C,)`` long tensor of inclusive end indices ``e - 1``
            - ``indicator``: ``(C, L)`` float32 binary mask of interval occupancy
    """
    intervals = enumerate_candidate_intervals(seq_length, allowed_lengths)
    c = len(intervals)
    starts = torch.tensor([s for s, _, _ in intervals], dtype=torch.long, device=device)
    last_bases = torch.tensor([e - 1 for _, e, _ in intervals], dtype=torch.long, device=device)
    indicator = torch.zeros((c, seq_length), dtype=torch.float32, device=device)
    for idx, (s, e, _) in enumerate(intervals):
        indicator[idx, s:e] = 1.0
    return starts, last_bases, indicator


def compute_structured_consistency_loss(
    seg_logits: torch.Tensor,
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    presence_logits: torch.Tensor,
    starts: torch.Tensor,
    last_bases: torch.Tensor,
    indicator: torch.Tensor,
) -> torch.Tensor:
    """Differentiable consistency loss aligning interval distribution with segmentation probs.

    Constructs a differentiable distribution ``q`` over all valid candidate intervals:
        ``interval_score[b, c] = log_softmax(start_logits)[b, s_c] + log_softmax(end_logits)[b, e_c - 1]``
        ``q = softmax(interval_score, dim=-1)``
        ``expected_occ = sigmoid(presence_logits)[:, None] * (q @ indicator)``
    Compares ``sigmoid(seg_logits)`` against ``expected_occ`` via MSE loss so gradients
    flow smoothly to all four prediction heads without any non-differentiable argmax.
    """
    start_lp = F.log_softmax(start_logits, dim=-1)  # (B, L)
    end_lp = F.log_softmax(end_logits, dim=-1)  # (B, L)
    interval_scores = start_lp[:, starts] + end_lp[:, last_bases]  # (B, C)
    q_interval = F.softmax(interval_scores, dim=-1)  # (B, C)
    pres_prob = torch.sigmoid(presence_logits).unsqueeze(1)  # (B, 1)
    expected_occ = pres_prob * torch.matmul(q_interval, indicator)  # (B, L)
    seg_prob = torch.sigmoid(seg_logits)  # (B, L)
    return F.mse_loss(seg_prob, expected_occ)


def decode_structured_intervals(
    seg_probs: np.ndarray,
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    presence_probs: np.ndarray,
    allowed_lengths: Sequence[int] = DEFAULT_ALLOWED_LENGTHS,
    w_start: float = 1.0,
    w_end: float = 1.0,
    w_seg: float = 1.0,
    presence_threshold: float = 0.5,
    known_motif_lengths: Sequence[int] | None = None,
) -> list[dict[str, object]]:
    """Decode structured ``[start, end)`` motif intervals from the 4 prediction heads.

    - Standalone mode (``known_motif_lengths=None``): searches over ``allowed_lengths``
      (never uses ground-truth motif length) and applies ``presence_threshold`` for the
      no-motif decision.
    - Known-length controlled mode (``known_motif_lengths`` supplied): restricts candidates
      to each sequence's explicitly provided length ``W`` (for fair Gibbs initialization
      comparison) and also returns the normalized candidate-start probability vector.
    """
    n, seq_len = seg_probs.shape
    # Stable log-softmax for start & end heads
    s_shift = start_logits - np.max(start_logits, axis=1, keepdims=True)
    s_lp = s_shift - np.log(np.sum(np.exp(s_shift), axis=1, keepdims=True))
    e_shift = end_logits - np.max(end_logits, axis=1, keepdims=True)
    e_lp = e_shift - np.log(np.sum(np.exp(e_shift), axis=1, keepdims=True))
    seg_clipped = np.clip(seg_probs, 1e-6, 1.0 - 1e-6)
    seg_lp = np.log(seg_clipped)

    results: list[dict[str, object]] = []
    for i in range(n):
        pres_p = float(presence_probs[i])
        lengths_i = (
            [int(known_motif_lengths[i])]
            if known_motif_lengths is not None
            else list(allowed_lengths)
        )

        best_score = -np.inf
        best_s, best_e, best_w = -1, -1, 0
        cand_scores_for_known: np.ndarray | None = None

        # Precompute prefix sum of seg_lp[i] for O(1) window mean
        csum = np.concatenate([[0.0], np.cumsum(seg_lp[i])])

        for w in lengths_i:
            m = seq_len - w + 1
            starts = np.arange(m)
            ends = starts + w
            mean_seg = (csum[ends] - csum[starts]) / float(w)
            scores = w_start * s_lp[i, starts] + w_end * e_lp[i, ends - 1] + w_seg * mean_seg
            if known_motif_lengths is not None:
                # Softmax-normalized candidate start distribution for Gibbs init
                sc_shift = scores - np.max(scores)
                sc_exp = np.exp(sc_shift)
                cand_scores_for_known = sc_exp / np.sum(sc_exp)
            idx = int(np.argmax(scores))
            if float(scores[idx]) > best_score:
                best_score = float(scores[idx])
                best_s = idx
                best_e = idx + w
                best_w = int(w)

        predicted_present = pres_p >= presence_threshold
        results.append(
            {
                "predicted_present": predicted_present,
                "presence_prob": pres_p,
                "best_start": best_s if predicted_present else -1,
                "best_end": best_e if predicted_present else -1,
                "best_length": best_w if predicted_present else 0,
                "conditional_start": best_s,
                "conditional_end": best_e,
                "conditional_length": best_w,
                "interval_score": best_score,
                "known_length_start_probs": cand_scores_for_known,
            }
        )
    return results


__all__ = [
    "DEFAULT_ALLOWED_LENGTHS",
    "build_interval_indicator_matrix",
    "compute_structured_consistency_loss",
    "decode_structured_intervals",
    "enumerate_candidate_intervals",
]
