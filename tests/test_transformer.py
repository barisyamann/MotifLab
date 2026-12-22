"""Unit tests for Stage 6 M5 Custom Transformer Encoder, gradients, checkpoints, and inference."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.transformer import (
    MotifTransformerEncoder,
    SinusoidalPositionalEncoding,
    load_transformer_checkpoint,
    predict_motif_mask,
    predict_motif_probabilities,
    predict_motif_start,
    score_candidate_windows,
)


def test_sinusoidal_positional_encoding_values_and_non_trainable() -> None:
    pe_mod = SinusoidalPositionalEncoding(d_model=32, max_len=128)
    # Non-trainable buffer (0 trainable parameters)
    assert sum(p.numel() for p in pe_mod.parameters()) == 0
    assert "pe" in dict(pe_mod.named_buffers())
    assert pe_mod.pe.shape == (1, 128, 32)

    # Exact formula checks: PE(0, 2i) = sin(0) = 0, PE(0, 2i+1) = cos(0) = 1
    assert torch.allclose(pe_mod.pe[0, 0, 0::2], torch.zeros(16), atol=1e-6)
    assert torch.allclose(pe_mod.pe[0, 0, 1::2], torch.ones(16), atol=1e-6)

    # Check pos=5, i=2 (dim 4 and 5)
    pos, i, d_model = 5, 2, 32
    denom = 10000.0 ** (2 * i / d_model)
    assert math.isclose(float(pe_mod.pe[0, pos, 2 * i]), math.sin(pos / denom), rel_tol=1e-5)
    assert math.isclose(float(pe_mod.pe[0, pos, 2 * i + 1]), math.cos(pos / denom), rel_tol=1e-5)


def test_transformer_shapes_no_builtin_transformer_and_grad_flow() -> None:
    torch.manual_seed(42)
    model = MotifTransformerEncoder(
        vocab_size=5, seq_length=128, d_model=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.1
    )
    # Verify none of the prohibited PyTorch Transformer modules are present
    for mod in model.modules():
        assert not isinstance(
            mod,
            (nn.Transformer, nn.TransformerEncoder, nn.TransformerEncoderLayer, nn.MultiheadAttention),
        )

    tokens = torch.randint(0, 5, (4, 128), dtype=torch.long)
    emb = model.embedding(tokens)
    assert emb.shape == (4, 128, 32)
    pe_out = model.pos_encoding(emb)
    assert pe_out.shape == (4, 128, 32)
    enc_out = model.layers[0](pe_out)
    assert enc_out.shape == (4, 128, 32)

    logits, attns = model(tokens, return_attention=True)
    assert logits.shape == (4, 128)
    assert len(attns) == 1 and attns[0].shape == (4, 2, 128, 128)

    # Weighted BCEWithLogitsLoss forward + backward + finite gradient flow
    targets = torch.zeros(4, 128, dtype=torch.float32)
    targets[:, 10:20] = 1.0
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]))
    loss = criterion(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
        assert float(param.grad.abs().sum()) > 0.0, f"Zero gradient in {name}"


def test_checkpoint_save_load_consistency(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = MotifTransformerEncoder()
    model.eval()
    tokens = torch.randint(0, 4, (3, 128), dtype=torch.long)
    with torch.no_grad():
        orig_probs = torch.sigmoid(model(tokens)).numpy()

    ckpt_path = tmp_path / "test_ckpt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": dict(model.config),
            "best_epoch": 1,
        },
        ckpt_path,
    )

    loaded_model, meta = load_transformer_checkpoint(ckpt_path, device="cpu")
    assert meta["best_epoch"] == 1
    loaded_probs = predict_motif_probabilities(loaded_model, tokens, device="cpu")
    np.testing.assert_allclose(loaded_probs, orig_probs, atol=1e-6)


def test_candidate_window_scoring_and_inference_helpers() -> None:
    probs_1d = np.array([0.1, 0.2, 0.8, 0.9, 0.7, 0.1, 0.0], dtype=np.float64)
    # motif_length=3 -> windows: [0.1,0.2,0.8]=1.1/3, [0.2,0.8,0.9]=1.9/3,
    # [0.8,0.9,0.7]=2.4/3=0.8, [0.9,0.7,0.1]=1.7/3, [0.7,0.1,0.0]=0.8/3
    win = score_candidate_windows(probs_1d, motif_length=3)
    assert win.shape == (5,)
    np.testing.assert_allclose(win, np.array([1.1, 1.9, 2.4, 1.7, 0.8]) / 3.0, atol=1e-12)

    start, end, score = predict_motif_start(probs_1d, motif_length=3)
    assert (start, end) == (2, 5)
    assert math.isclose(score, 0.8, rel_tol=1e-12)

    # Threshold rejection
    s_rej, e_rej, _ = predict_motif_start(probs_1d, motif_length=3, threshold=0.95)
    assert (s_rej, e_rej) == (-1, -1)

    # 2D batch window scoring + binary mask
    probs_2d = np.stack([probs_1d, probs_1d[::-1]], axis=0)
    win_2d = score_candidate_windows(probs_2d, motif_length=3)
    assert win_2d.shape == (2, 5)
    mask = predict_motif_mask(probs_1d, threshold=0.5)
    np.testing.assert_array_equal(mask, np.array([0, 0, 1, 1, 1, 0, 0], dtype=np.int8))
