"""Unit tests for M5_V2, M5_V3, M5_V4, M5_V5 and advanced evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.dna_utils import integer_encode
from src.evaluation import compute_pr_auc, evaluate_window_ranking, random_window_baseline
from src.models.attention import CustomMultiHeadSelfAttention
from src.models.tokenization import (
    encode_centered_kmers_numpy,
    extract_centered_kmers,
    kmer_str_to_id,
    kmer_vocab_size,
    tokens_to_centered_kmers_torch,
)
from src.models.transformer import (
    MotifTransformerEncoder,
    mask_and_normalize_start_logits,
    predict_motif_probabilities,
    predict_start_logits,
)
from src.torch_dataset import MotifSequenceDataset


def test_centered_3mer_and_5mer_tokenization_and_boundaries() -> None:
    seq = "ACGTAC"
    kmers_3 = extract_centered_kmers(seq, k=3)
    assert kmers_3 == ["NAC", "ACG", "CGT", "GTA", "TAC", "ACN"]

    ids_np = encode_centered_kmers_numpy(seq, k=3)
    expected = np.array([kmer_str_to_id(w) for w in kmers_3], dtype=np.int64)
    np.testing.assert_array_equal(ids_np, expected)

    # Torch tensorized helper must match NumPy exactly for k=3 and k=5
    t_1mer = torch.from_numpy(integer_encode(seq)).unsqueeze(0)
    t_3mer = tokens_to_centered_kmers_torch(t_1mer, k=3)
    np.testing.assert_array_equal(t_3mer[0].numpy(), ids_np)

    kmers_5 = extract_centered_kmers(seq, k=5)
    assert kmers_5[0] == "NNACG" and kmers_5[-1] == "TACNN"
    ids_5_np = encode_centered_kmers_numpy(seq, k=5)
    t_5mer = tokens_to_centered_kmers_torch(t_1mer, k=5)
    np.testing.assert_array_equal(t_5mer[0].numpy(), ids_5_np)
    assert kmer_vocab_size(3) == 125 and kmer_vocab_size(5) == 3125


def test_relative_position_indexing_clipping_broadcasting_and_grad() -> None:
    max_d = 4
    idx = CustomMultiHeadSelfAttention.build_relative_position_indices(seq_len=10, max_relative_distance=max_d)
    assert idx.shape == (10, 10)
    # Diagonal (j - i = 0) -> bucket max_d
    assert torch.all(torch.diag(idx) == max_d)
    # Clipping at +max_d and -max_d
    assert int(idx[0, 9]) == 2 * max_d
    assert int(idx[9, 0]) == 0
    assert int(idx[2, 5]) == max_d + 3

    attn = CustomMultiHeadSelfAttention(
        d_model=64, n_heads=4, dropout=0.0, use_relative_bias=True, max_relative_distance=32
    )
    bias = attn.get_relative_position_bias(seq_len=128, device=torch.device("cpu"))
    assert bias.shape == (1, 4, 128, 128)

    x = torch.randn(2, 128, 64, requires_grad=True)
    out, weights = attn(x, return_attention=True)
    assert out.shape == (2, 128, 64)
    assert weights.shape == (2, 4, 128, 128)
    out.sum().backward()
    assert attn.relative_position_bias_table.grad is not None
    assert torch.isfinite(attn.relative_position_bias_table.grad).all()
    assert float(attn.relative_position_bias_table.grad.abs().sum()) > 0.0


def test_v2_v3_v4_v5_shapes_param_limits_and_unk_fallback() -> None:
    configs = {
        "V2": dict(d_model=64, n_heads=4, n_layers=2, d_ff=128, tokenization="1mer_3mer",
                   use_relative_bias=False, emb_dim_1mer=16, emb_dim_3mer=48),
        "V3": dict(d_model=64, n_heads=4, n_layers=2, d_ff=128, tokenization="1mer_3mer",
                   use_relative_bias=True, max_relative_distance=32, emb_dim_1mer=16, emb_dim_3mer=48),
        "V4": dict(d_model=64, n_heads=4, n_layers=2, d_ff=128, tokenization="1mer_3mer_5mer",
                   use_relative_bias=True, max_relative_distance=32, emb_dim_1mer=16, emb_dim_3mer=24, emb_dim_5mer=24),
        "V5": dict(d_model=64, n_heads=4, n_layers=2, d_ff=128, tokenization="1mer_3mer_5mer",
                   use_relative_bias=True, max_relative_distance=32, emb_dim_1mer=16, emb_dim_3mer=24, emb_dim_5mer=24,
                   use_start_head=True),
    }
    tokens = torch.randint(0, 5, (3, 128), dtype=torch.long)
    for name, cfg in configs.items():
        model = MotifTransformerEncoder(**cfg)
        n_params = model.count_parameters(trainable_only=True)
        assert n_params < 250_000, f"{name} exceeded 250k params: {n_params}"
        out = model.forward_outputs(tokens, return_attention=True)
        assert out["seg_logits"].shape == (3, 128)
        assert len(out["attentions"]) == 2
        if name == "V5":
            assert out["start_logits"].shape == (3, 129)

    # Verify V4 5-mer UNK fallback maps unseen tokens to unk_5mer_id without crashing
    v4 = MotifTransformerEncoder(**configs["V4"])
    v4.set_seen_5mer_ids([0, 1, 2])
    probs = predict_motif_probabilities(v4, tokens)
    assert probs.shape == (3, 128) and np.all(np.isfinite(probs))


def test_v5_multitask_loss_valid_start_masking_and_rc_target() -> None:
    model = MotifTransformerEncoder(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        tokenization="1mer_3mer_5mer", use_relative_bias=True,
        max_relative_distance=32, use_start_head=True,
    )
    # Dataset with 1 positive and 1 negative, always RC-augmented
    df = pd.DataFrame(
        [
            {
                "Sequence_ID": "P1", "Sequence": "A" * 10 + "CACGTG" + "T" * 112, "TF_Name": "MAX",
                "Is_Positive": True, "Motif_Start": 10, "Motif_End": 16, "Motif_Length": 6,
                "Mutation_Rate": 0.0, "Motif_Mask": "0" * 10 + "1" * 6 + "0" * 112,
            },
            {
                "Sequence_ID": "N1", "Sequence": "C" * 128, "TF_Name": "NONE",
                "Is_Positive": False, "Motif_Start": -1, "Motif_End": -1, "Motif_Length": 0,
                "Mutation_Rate": 0.0, "Motif_Mask": "0" * 128,
            },
        ]
    )
    ds_rc = MotifSequenceDataset(df=df, augment_rc=True, rc_prob=1.0, seq_length=128)
    pos_item = ds_rc[0]
    neg_item = ds_rc[1]
    assert int(pos_item["start_target"]) == 128 - 16 == 112
    assert int(neg_item["start_target"]) == 128

    tokens = torch.stack([pos_item["tokens"], neg_item["tokens"]], dim=0)
    masks = torch.stack([pos_item["mask"], neg_item["mask"]], dim=0)
    start_targets = torch.stack([pos_item["start_target"], neg_item["start_target"]], dim=0)

    seg_logits, start_logits = model(tokens)
    seg_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([10.0]))(seg_logits, masks)
    start_loss = nn.CrossEntropyLoss()(start_logits, start_targets)
    total_loss = seg_loss + 0.5 * start_loss
    assert torch.isfinite(total_loss)
    total_loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Valid start masking & normalization excluding no-motif class
    raw_logits = predict_start_logits(model, tokens)
    assert raw_logits.shape == (2, 129)
    valid_probs, no_motif_prob = mask_and_normalize_start_logits(raw_logits, motif_length=21, seq_length=128)
    assert valid_probs.shape == (2, 108)  # 128 - 21 + 1 = 108 valid start positions
    np.testing.assert_allclose(valid_probs.sum(axis=1), np.ones(2), atol=1e-9)
    assert np.all((no_motif_prob >= 0.0) & (no_motif_prob <= 1.0))


def test_pr_auc_random_baseline_and_window_ranking() -> None:
    # Perfect ranking -> PR-AUC == 1.0
    assert math.isclose(compute_pr_auc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0, rel_tol=1e-9)
    # Random baseline for REST (W=21, L=128 -> M=108)
    rb = random_window_baseline(128, 21)
    assert rb["num_windows"] == 108
    assert math.isclose(rb["top1_accuracy"], 1.0 / 108, abs_tol=1e-4)
    assert math.isclose(rb["top5_accuracy"], 5.0 / 108, abs_tol=1e-4)

    # Window ranking exact check
    s1 = np.zeros(123)
    s1[10] = 0.9
    s2 = np.zeros(123)
    s2[20] = 0.8
    s2[50] = 0.9  # rank of true start 20 is 2
    res = evaluate_window_ranking([s1, s2], [10, 20], [6, 6], seq_length=128)
    assert res["top1_window_accuracy"] == 0.5
    assert res["top3_window_accuracy"] == 1.0
    assert res["window_mae"] == 15.0  # (0 + 30) / 2
    assert res["mean_start_rank"] == 1.5
