"""Centered k-mer DNA tokenization utilities for M5_V2, M5_V3, M5_V4, and M5_V5.

Vocabulary convention (consistent with ``src.config.TOKEN_TO_ID``):
    Base alphabet: ``A=0, C=1, G=2, T=3, N=4`` (radix 5).
    For any odd window size ``k`` (1, 3, 5), each position ``i`` in a sequence of length ``L``
    is padded on both sides with ``pad = (k - 1) // 2`` copies of ``'N'`` (token 4).

    Example for ``k = 3`` and ``"ACGTAC"``:
        Padded string: ``"NACGTACN"``
        Centered 3-mers: ``["NAC", "ACG", "CGT", "GTA", "TAC", "ACN"]``

    Each centered k-mer is mapped deterministically to an integer in ``[0, 5^k - 1]``
    using base-5 positional encoding:
        ``id(w_0 ... w_{k-1}) = sum_{j=0}^{k-1} id(w_j) * 5^(k - 1 - j)``

    Vocab sizes:
        - 1-mer: ``5^1 = 5``
        - 3-mer: ``5^3 = 125``
        - 5-mer: ``5^5 = 3,125`` (plus optional UNK fallback index ``3,125`` if enabled)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from src.config import TOKEN_TO_ID
from src.dna_utils import integer_encode, validate_sequence

BASE_RADIX = 5
N_TOKEN_ID = TOKEN_TO_ID["N"]  # 4


def kmer_vocab_size(k: int) -> int:
    """Return total base-5 vocabulary size ``5^k`` for centered k-mers."""
    if k < 1 or k % 2 == 0:
        raise ValueError(f"Centered k-mer size k must be a positive odd integer, got {k}.")
    return int(BASE_RADIX**k)


def extract_centered_kmers(seq: str, k: int) -> list[str]:
    """Extract length-``L`` list of centered ``k``-mer strings with ``'N'`` boundary padding."""
    if k < 1 or k % 2 == 0:
        raise ValueError(f"Centered k-mer size k must be a positive odd integer, got {k}.")
    if not validate_sequence(seq, allow_n=True):
        raise ValueError(f"Invalid DNA sequence: {seq!r}")
    clean = seq.upper()
    pad = (k - 1) // 2
    padded = ("N" * pad) + clean + ("N" * pad)
    return [padded[i : i + k] for i in range(len(clean))]


def kmer_str_to_id(kmer: str) -> int:
    """Convert a k-mer string over ``{A, C, G, T, N}`` to its base-5 integer ID."""
    idx = 0
    for ch in kmer.upper():
        idx = idx * BASE_RADIX + TOKEN_TO_ID[ch]
    return idx


def encode_centered_kmers_numpy(seq: str, k: int) -> np.ndarray:
    """Encode a DNA sequence into a 1D ``np.int64`` array of centered ``k``-mer token IDs."""
    if k == 1:
        return integer_encode(seq)
    if k < 1 or k % 2 == 0:
        raise ValueError(f"Centered k-mer size k must be a positive odd integer, got {k}.")
    tokens = integer_encode(seq)
    pad = (k - 1) // 2
    padded = np.pad(tokens, (pad, pad), mode="constant", constant_values=N_TOKEN_ID)
    L = tokens.shape[0]
    out = np.zeros(L, dtype=np.int64)
    for offset in range(k):
        out = out * BASE_RADIX + padded[offset : offset + L]
    return out


def tokens_to_centered_kmers_torch(tokens: torch.Tensor, k: int) -> torch.Tensor:
    """Convert integer 1-mer token tensor ``(B, L)`` to centered ``k``-mer IDs ``(B, L)``.

    Exact tensorized equivalent of ``encode_centered_kmers_numpy`` using ``N_TOKEN_ID = 4``
    boundary padding.
    """
    if k == 1:
        return tokens
    if k < 1 or k % 2 == 0:
        raise ValueError(f"Centered k-mer size k must be a positive odd integer, got {k}.")
    pad = (k - 1) // 2
    batch_size, seq_len = tokens.shape
    pad_tensor = torch.full(
        (batch_size, pad), N_TOKEN_ID, dtype=tokens.dtype, device=tokens.device
    )
    padded = torch.cat([pad_tensor, tokens, pad_tensor], dim=1)  # (B, L + 2*pad)
    out = torch.zeros_like(tokens)
    for offset in range(k):
        out = out * BASE_RADIX + padded[:, offset : offset + seq_len]
    return out


def compute_kmer_vocab_coverage(
    train_sequences: Sequence[str],
    val_sequences: Sequence[str],
    k: int = 5,
    include_rc_in_train: bool = True,
) -> dict[str, object]:
    """Measure centered k-mer vocabulary coverage and unseen-token rate in validation."""
    from src.dna_utils import reverse_complement

    train_seen: set[int] = set()
    for seq in train_sequences:
        train_seen.update(encode_centered_kmers_numpy(seq, k).tolist())
        if include_rc_in_train:
            train_seen.update(encode_centered_kmers_numpy(reverse_complement(seq), k).tolist())

    val_total_positions = 0
    val_unseen_positions = 0
    val_unique: set[int] = set()
    val_unseen_unique: set[int] = set()
    for seq in val_sequences:
        ids = encode_centered_kmers_numpy(seq, k).tolist()
        val_total_positions += len(ids)
        for tid in ids:
            val_unique.add(tid)
            if tid not in train_seen:
                val_unseen_positions += 1
                val_unseen_unique.add(tid)

    total_possible = kmer_vocab_size(k)
    return {
        "k": k,
        "total_possible_tokens": total_possible,
        "train_unique_tokens": len(train_seen),
        "train_vocab_coverage": round(len(train_seen) / total_possible, 6),
        "val_unique_tokens": len(val_unique),
        "val_unseen_unique_tokens": len(val_unseen_unique),
        "val_total_positions": val_total_positions,
        "val_unseen_positions": val_unseen_positions,
        "val_unseen_position_rate": round(val_unseen_positions / max(1, val_total_positions), 6),
    }


__all__ = [
    "BASE_RADIX",
    "N_TOKEN_ID",
    "compute_kmer_vocab_coverage",
    "encode_centered_kmers_numpy",
    "extract_centered_kmers",
    "kmer_str_to_id",
    "kmer_vocab_size",
    "tokens_to_centered_kmers_torch",
]
