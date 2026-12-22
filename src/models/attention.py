"""Custom multi-head self-attention.

(1) Project embeddings to Q, K and V. (2) Split into attention heads.
(3) Compute Q @ K.T / sqrt(head size), add relative bias and local masks.
(4) Apply softmax and multiply by V. (5) Combine heads and project the output.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class CustomMultiHeadSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention built from primitive Linear + matmul ops.

    Supports:
        - Custom learnable per-head clipped relative position bias (M5_V3+):
              ``Scores = (Q @ K^T) / sqrt(D_h) + RelativePositionBias``
        - Hybrid local-global attention heads (M5_V6+):
              First ``n_local_heads`` attend only within ``|i - j| <= local_radius`` via
              an explicit manual boolean mask; remaining global heads attend to the full sequence.
    """

    def __init__(
        self,
        d_model: int = 32,
        n_heads: int = 2,
        dropout: float = 0.1,
        use_relative_bias: bool = False,
        max_relative_distance: int = 32,
        n_local_heads: int = 0,
        local_radius: int = 24,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1:
            raise ValueError(f"d_model and n_heads must be >= 1, got {d_model}, {n_heads}.")
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        if max_relative_distance < 1:
            raise ValueError(
                f"max_relative_distance must be >= 1, got {max_relative_distance}."
            )
        if not (0 <= n_local_heads <= n_heads):
            raise ValueError(
                f"n_local_heads ({n_local_heads}) must be in [0, n_heads={n_heads}]."
            )
        if local_radius < 0:
            raise ValueError(f"local_radius must be >= 0, got {local_radius}.")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.scale = math.sqrt(self.d_head)
        self.use_relative_bias = bool(use_relative_bias)
        self.max_relative_distance = int(max_relative_distance)
        self.n_local_heads = int(n_local_heads)
        self.local_radius = int(local_radius)

        self.w_q = nn.Linear(self.d_model, self.d_model)
        self.w_k = nn.Linear(self.d_model, self.d_model)
        self.w_v = nn.Linear(self.d_model, self.d_model)
        self.w_o = nn.Linear(self.d_model, self.d_model)
        self.attn_dropout = nn.Dropout(dropout)

        if self.use_relative_bias:
            num_buckets = 2 * self.max_relative_distance + 1
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros(self.n_heads, num_buckets, dtype=torch.float32)
            )
        else:
            self.register_parameter("relative_position_bias_table", None)

    @staticmethod
    def build_local_attention_mask(
        seq_len: int,
        local_radius: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Return boolean ``(L, L)`` mask where ``True`` indicates DISALLOWED (``|i - j| > radius``)."""
        pos = torch.arange(seq_len, dtype=torch.long, device=device)
        dist = torch.abs(pos.unsqueeze(0) - pos.unsqueeze(1))
        return dist > local_radius

    @staticmethod
    def build_relative_position_indices(
        seq_len: int,
        max_relative_distance: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Build ``(L, L)`` clipped relative distance indices in ``[0, 2 * max_rel_dist]``.

        Entry ``(i, j)`` encodes ``clip(j - i, -D, +D) + D`` where ``D = max_relative_distance``.
        """
        positions = torch.arange(seq_len, dtype=torch.long, device=device)
        rel_dist = positions.unsqueeze(0) - positions.unsqueeze(1)  # (L, L): j - i
        clipped = torch.clamp(rel_dist, -max_relative_distance, max_relative_distance)
        return clipped + max_relative_distance

    def get_relative_position_bias(
        self,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return relative position bias tensor of shape ``(1, H, L, L)`` for broadcasting."""
        assert self.relative_position_bias_table is not None
        indices = self.build_relative_position_indices(
            seq_len, self.max_relative_distance, device=device
        )  # (L, L)
        bias = self.relative_position_bias_table[:, indices]  # (H, L, L)
        return bias.unsqueeze(0)  # (1, H, L, L)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape ``(B, L, D)`` -> ``(B, H, L, D_h)``."""
        batch_size, seq_len, _ = x.shape
        return x.reshape(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """Concatenate heads ``(B, H, L, D_h)`` -> ``(B, L, D)``."""
        batch_size, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().reshape(batch_size, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute multi-head self-attention over ``x`` of shape ``(B, L, D)``."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected input shape (B, L, {self.d_model}), got {tuple(x.shape)}."
            )

        # 1. Each token produces a query, key and value for every head.
        query = self._split_heads(self.w_q(x))
        key = self._split_heads(self.w_k(x))
        value = self._split_heads(self.w_v(x))

        # 2. Compare every query with the keys of the other tokens.
        scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        if self.use_relative_bias:
            scores = scores + self.get_relative_position_bias(x.size(1), x.device)

        if self.n_local_heads > 0:
            disallow = self.build_local_attention_mask(
                x.size(1), self.local_radius, device=x.device
            )  # (L, L)
            head_mask = torch.zeros(
                (1, self.n_heads, x.size(1), x.size(1)), dtype=torch.bool, device=x.device
            )
            head_mask[:, : self.n_local_heads, :, :] = disallow.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(head_mask, -1e9)

        # 3. Normalize the scores into attention probabilities.
        attn_weights = torch.softmax(scores, dim=-1)  # (B, H, L, L)
        dropped_weights = self.attn_dropout(attn_weights)

        # 4. Combine the weighted values from all heads.
        context = torch.matmul(dropped_weights, value)
        combined_heads = self._combine_heads(context)
        output = self.w_o(combined_heads)

        if return_attention:
            return output, attn_weights
        return output


__all__ = ["CustomMultiHeadSelfAttention"]
