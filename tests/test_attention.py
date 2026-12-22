"""Unit tests for Stage 6 Custom Multi-Head Self-Attention."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.models.attention import CustomMultiHeadSelfAttention


def test_attention_shapes_and_softmax_row_sums() -> None:
    torch.manual_seed(42)
    attn = CustomMultiHeadSelfAttention(d_model=32, n_heads=2, dropout=0.0)
    attn.eval()

    x = torch.randn(4, 128, 32)
    q = attn._split_heads(attn.w_q(x))
    k = attn._split_heads(attn.w_k(x))
    v = attn._split_heads(attn.w_v(x))
    assert q.shape == (4, 2, 128, 16)
    assert k.shape == (4, 2, 128, 16)
    assert v.shape == (4, 2, 128, 16)

    out, weights = attn(x, return_attention=True)
    assert weights.shape == (4, 2, 128, 128)
    assert out.shape == (4, 128, 32)
    assert torch.all(weights >= 0.0)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(4, 2, 128), atol=1e-6, rtol=1e-6)

    # Confirm no built-in PyTorch MultiheadAttention is used
    for mod in attn.modules():
        assert not isinstance(mod, nn.MultiheadAttention)


def test_attention_hand_verifiable_small_matrices() -> None:
    """Verify QK^T / sqrt(d_h), softmax, and multi-head concatenation against exact NumPy math."""
    attn = CustomMultiHeadSelfAttention(d_model=4, n_heads=2, dropout=0.0)
    attn.eval()
    with torch.no_grad():
        for proj in (attn.w_q, attn.w_k, attn.w_v, attn.w_o):
            proj.weight.copy_(torch.eye(4))
            proj.bias.zero_()

    # Single sequence of length 3, d_model=4 (2 heads of d_head=2)
    x_np = np.array(
        [
            [
                [1.0, 0.0, 2.0, 0.0],
                [0.0, 1.0, 0.0, 2.0],
                [1.0, 1.0, 1.0, 1.0],
            ]
        ],
        dtype=np.float32,
    )
    out, weights = attn(torch.from_numpy(x_np), return_attention=True)

    # Manual calculation per head
    scale = math.sqrt(2.0)
    head_outputs = []
    head_weights = []
    for h in range(2):
        xh = x_np[0, :, 2 * h : 2 * (h + 1)]  # (3, 2)
        scores = (xh @ xh.T) / scale
        scores = scores - scores.max(axis=-1, keepdims=True)
        w = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        head_weights.append(w)
        head_outputs.append(w @ xh)

    expected_weights = np.stack(head_weights, axis=0)[np.newaxis, ...]  # (1, 2, 3, 3)
    expected_out = np.concatenate(head_outputs, axis=-1)[np.newaxis, ...]  # (1, 3, 4)

    np.testing.assert_allclose(weights.detach().numpy(), expected_weights, atol=1e-6)
    np.testing.assert_allclose(out.detach().numpy(), expected_out, atol=1e-6)


def test_attention_invalid_dims() -> None:
    with pytest.raises(ValueError):
        CustomMultiHeadSelfAttention(d_model=30, n_heads=4)
    attn = CustomMultiHeadSelfAttention(d_model=32, n_heads=2)
    with pytest.raises(ValueError):
        attn(torch.randn(2, 128, 16))
