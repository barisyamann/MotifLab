"""In-Silico Mutagenesis (ISM) and causal perturbation explainability for M5_V10.

For a DNA sequence X of length L and a frozen MotifTransformerEncoder:
  1. Compute baseline scalar motif score S(X) (sum of segmentation probabilities inside
     the predicted motif window [s, s + W) + presence_logit, or peak segmentation score).
  2. Generate all 3 * L single-nucleotide point mutations X^{(pos, alt)} (mutating
     position pos in {0..L-1} to each of the 3 alternative bases in {A, C, G, T}).
  3. Run a single batched no-grad forward pass on all 3 * L mutants.
  4. Compute the ISM attribution matrix:
         Delta(pos, b) = S(X^{(pos, b)}) - S(X)   (with Delta(pos, ref_base) = 0)
     and per-position importance (sensitivity to mutation):
         Importance(pos) = -mean_{b != ref} Delta(pos, b)
     High positive Importance(pos) means mutating position pos strongly *decreases*
     the model's motif confidence -> position pos is causally essential for motif
     recognition!

Also supports computing the Pearson correlation between per-position ISM importance
inside the motif window and the JASPAR reference Information Content (bits) per column!
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.dna_utils import integer_encode
from src.models.transformer import MotifTransformerEncoder

BASES = ("A", "C", "G", "T")


@torch.no_grad()
def compute_in_silico_mutagenesis(
    sequence: str,
    model: MotifTransformerEncoder,
    *,
    target_interval: tuple[int, int] | None = None,
    device: torch.device | str = "cpu",
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compute exhaustive single-nucleotide In-Silico Mutagenesis (ISM) attributions."""
    seq = sequence.upper()
    L = len(seq)
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    base_enc = integer_encode(seq)
    base_tok = torch.from_numpy(base_enc).unsqueeze(0).long().to(dev)
    base_out = model.forward_outputs(base_tok)
    base_seg = torch.sigmoid(base_out["seg_logits"][0]).cpu().numpy().astype(np.float64)
    base_pres = float(base_out["presence_logits"][0].cpu().item()) if "presence_logits" in base_out else 0.0

    if target_interval is None:
        # Focus on the top-scoring 15-bp region around max segmentation prob
        peak = int(np.argmax(base_seg))
        s = max(0, peak - 7)
        e = min(L, s + 15)
        target_interval = (s, e)
    s, e = target_interval

    def scalar_score(seg_p: np.ndarray, pres_l: np.ndarray | None) -> np.ndarray:
        win_score = seg_p[:, s:e].mean(axis=1)
        if pres_l is not None:
            return win_score + 0.1 * (1.0 / (1.0 + np.exp(-pres_l)))
        return win_score

    base_scalar = float(scalar_score(base_seg[None, :], np.array([base_pres]) if "presence_logits" in base_out else None)[0])

    # Build all 3 * L single-base mutants
    mut_list = []
    mut_coords: list[tuple[int, int]] = []
    for pos in range(L):
        ref_id = int(base_enc[pos])
        for alt_id in range(4):
            if alt_id == ref_id:
                continue
            m = base_enc.copy()
            m[pos] = alt_id
            mut_list.append(m)
            mut_coords.append((pos, alt_id))

    mut_arr = np.stack(mut_list, axis=0)  # (3*L, L)
    mut_scores = np.zeros(len(mut_list), dtype=np.float64)

    for b0 in range(0, len(mut_list), batch_size):
        b1 = min(b0 + batch_size, len(mut_list))
        tok = torch.from_numpy(mut_arr[b0:b1]).long().to(dev)
        out = model.forward_outputs(tok)
        seg_p = torch.sigmoid(out["seg_logits"]).cpu().numpy().astype(np.float64)
        pres_l = out["presence_logits"].cpu().numpy().astype(np.float64) if "presence_logits" in out else None
        mut_scores[b0:b1] = scalar_score(seg_p, pres_l)

    delta_matrix = np.zeros((4, L), dtype=np.float64)
    for (pos, alt_id), sc in zip(mut_coords, mut_scores):
        delta_matrix[alt_id, pos] = sc - base_scalar

    # Importance(pos) = mean drop in motif score when mutating away from reference base
    importance = np.zeros(L, dtype=np.float64)
    for pos in range(L):
        ref_id = int(base_enc[pos])
        alts = [delta_matrix[a, pos] for a in range(4) if a != ref_id]
        importance[pos] = -float(np.mean(alts))

    return {
        "sequence": seq,
        "target_interval": (int(s), int(e)),
        "base_score": base_scalar,
        "delta_matrix": delta_matrix,  # (4, L)
        "importance": importance,      # (L,)
        "base_seg_probs": base_seg,
    }
