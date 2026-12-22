"""Comprehensive unit tests for Phases A–G (D2_BIO, V6 Local-Global, V7 Conv-Stem/CNN,
V8 RC-Symmetry, V9 Structured 4-Head + Decoder + Consistency Loss, and Phase G Losses).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.attention import CustomMultiHeadSelfAttention
from src.models.structured_decoder import (
    build_interval_indicator_matrix,
    compute_structured_consistency_loss,
    decode_structured_intervals,
    enumerate_candidate_intervals,
)
from src.models.transformer import (
    MotifTransformerEncoder,
    load_transformer_checkpoint,
    predict_all_heads,
    reverse_complement_tokens_torch,
)
from src.scaled_dataset import (
    build_biological_dataset,
    build_first_order_markov_matrix,
    dinucleotide_shuffle,
    generate_markov_background,
    mutate_motif_independent,
)
from src.torch_dataset import MotifSequenceDataset
from src.training import soft_dice_loss


def test_markov_background_dinuc_shuffle_and_bio_dataset(tmp_path: Path) -> None:
    trans = build_first_order_markov_matrix(gc_prob=0.60, cpg_suppression=0.45)
    assert trans.shape == (4, 4)
    np.testing.assert_allclose(trans.sum(axis=1), np.ones(4), atol=1e-12)

    rng = np.random.default_rng(7)
    seq = generate_markov_background(128, rng, gc_prob=0.65)
    assert len(seq) == 128 and set(seq) <= set("ACGT")

    # Dinucleotide shuffle must preserve exact dinucleotide counts
    shuf = dinucleotide_shuffle(seq, rng)
    assert len(shuf) == len(seq)
    orig_dinucs = Counter(seq[i : i + 2] for i in range(len(seq) - 1))
    shuf_dinucs = Counter(shuf[i : i + 2] for i in range(len(shuf) - 1))
    assert orig_dinucs == shuf_dinucs

    # Independent mutation mode
    m = "CACGTGCACGTG"
    assert mutate_motif_independent(m, 0.0, rng) == m
    assert len(mutate_motif_independent(m, 0.3, rng)) == len(m)

    # Small biological dataset smoke generation + JASPAR negative screening + RC coords
    csv_path = tmp_path / "bio_smoke.csv"
    df, meta = build_biological_dataset(n_total=40, output_csv=csv_path, split_name="smoke", seed=99)
    assert len(df) == 40
    assert meta["duplicate_count"] == 0
    pos = df[df["Is_Positive"] == True]  # noqa: E712
    assert set(pos["Strand"].unique()) == {"+", "-"}
    for _, r in pos.iterrows():
        s, e = int(r["Motif_Start"]), int(r["Motif_End"])
        assert str(r["Sequence"])[s:e] == str(r["Inserted_Motif"])


def test_v6_local_global_attention_mask_and_relative_only() -> None:
    torch.manual_seed(42)
    attn = CustomMultiHeadSelfAttention(
        d_model=96, n_heads=6, dropout=0.0,
        use_relative_bias=True, max_relative_distance=32,
        n_local_heads=4, local_radius=8,
    )
    attn.eval()
    x = torch.randn(2, 40, 96, requires_grad=True)
    out, weights = attn(x, return_attention=True)
    assert out.shape == (2, 40, 96)
    assert weights.shape == (2, 6, 40, 40)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(2, 6, 40), atol=1e-6, rtol=1e-6)

    # Local heads (0..3) must have ~0 attention weight beyond radius 8
    disallow = CustomMultiHeadSelfAttention.build_local_attention_mask(40, 8)
    local_far = weights[:, :4, :, :][:, :, disallow]
    assert float(local_far.detach().max()) < 1e-6
    # Global heads (4..5) must attend beyond radius 8
    global_far = weights[:, 4:, :, :][:, :, disallow]
    assert float(global_far.detach().max()) > 1e-3

    out.sum().backward()
    assert attn.relative_position_bias_table.grad is not None
    assert torch.isfinite(attn.relative_position_bias_table.grad).all()

    # Relative-only model has NO absolute positional encoding
    v6 = MotifTransformerEncoder(
        d_model=96, n_heads=6, n_layers=3, d_ff=192,
        tokenization="1mer_3mer_5mer", use_relative_bias=True,
        use_absolute_pe=False, n_local_heads=4, local_radius=24,
    )
    assert v6.pos_encoding is None
    assert v6.count_parameters() < 1_000_000


def test_v7_conv_stem_and_cnn_only_baseline_shapes() -> None:
    tokens = torch.randint(0, 4, (3, 128), dtype=torch.long)
    # Conv-Transformer (V7)
    v7 = MotifTransformerEncoder(
        d_model=96, n_heads=6, n_layers=3, d_ff=192,
        tokenization="1mer_3mer_5mer", use_relative_bias=True,
        use_absolute_pe=False, n_local_heads=4, local_radius=24,
        use_conv_stem=True, conv_kernels=(5, 11, 21), use_start_head=True,
    )
    seg, st = v7(tokens)
    assert seg.shape == (3, 128) and st.shape == (3, 129)
    assert v7.count_parameters() < 1_000_000

    # CNN-only baseline (n_layers=0, same conv stem & heads)
    cnn = MotifTransformerEncoder(
        d_model=96, n_heads=6, n_layers=0, d_ff=192,
        tokenization="1mer_3mer_5mer", use_absolute_pe=False,
        use_conv_stem=True, conv_kernels=(5, 11, 21), use_start_head=True,
    )
    seg_c, st_c = cnn(tokens)
    assert seg_c.shape == (3, 128) and st_c.shape == (3, 129)
    assert len(cnn.layers) == 0


def test_v8_reverse_complement_exact_output_symmetry() -> None:
    torch.manual_seed(11)
    model = MotifTransformerEncoder(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        tokenization="1mer_3mer_5mer", use_relative_bias=True,
        use_absolute_pe=False, use_conv_stem=True,
        rc_symmetric=True, use_structured_heads=True,
    )
    model.eval()
    tokens = torch.randint(0, 4, (2, 128), dtype=torch.long)
    rc_tokens = reverse_complement_tokens_torch(tokens)

    with torch.no_grad():
        out_f = model.forward_outputs(tokens)
        out_r = model.forward_outputs(rc_tokens)

    # Exact symmetry: seg(rc) == flip(seg(fwd)), presence(rc) == presence(fwd),
    # start(rc) == flip(end(fwd)), end(rc) == flip(start(fwd))
    torch.testing.assert_close(out_r["seg_logits"], torch.flip(out_f["seg_logits"], dims=[1]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_r["presence_logits"], out_f["presence_logits"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_r["start_logits"], torch.flip(out_f["end_logits"], dims=[1]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_r["end_logits"], torch.flip(out_f["start_logits"], dims=[1]), atol=1e-5, rtol=1e-5)


def test_v9_structured_heads_consistency_loss_decoder_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = MotifTransformerEncoder(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        tokenization="1mer_3mer_5mer", use_relative_bias=True,
        use_absolute_pe=False, use_conv_stem=True,
        rc_symmetric=True, use_structured_heads=True,
    )
    # Positive example ending at coordinate 128 (inclusive last_base = 127) + negative example
    df = pd.DataFrame(
        [
            {
                "Sequence_ID": "P_END128", "Sequence": "A" * 122 + "CACGTG", "TF_Name": "MAX",
                "Is_Positive": True, "Motif_Start": 122, "Motif_End": 128, "Motif_Length": 6,
                "Mutation_Rate": 0.0, "Motif_Mask": "0" * 122 + "1" * 6,
            },
            {
                "Sequence_ID": "N_ZERO", "Sequence": "G" * 128, "TF_Name": "NONE",
                "Is_Positive": False, "Motif_Start": -1, "Motif_End": -1, "Motif_Length": 0,
                "Mutation_Rate": 0.0, "Motif_Mask": "0" * 128,
            },
        ]
    )
    ds = MotifSequenceDataset(df=df, augment_rc=False)
    assert int(ds[0]["end_pos_target"]) == 127  # represents end=128 cleanly
    assert int(ds[1]["start_pos_target"]) == -100 and int(ds[1]["end_pos_target"]) == -100
    assert float(ds[0]["presence_target"]) == 1.0 and float(ds[1]["presence_target"]) == 0.0

    tokens = torch.stack([ds[0]["tokens"], ds[1]["tokens"]], dim=0)
    out = model.forward_outputs(tokens)
    starts, last_b, ind = build_interval_indicator_matrix(128, (6, 15, 21))
    assert len(enumerate_candidate_intervals(128, (6, 15, 21))) == 123 + 114 + 108 == 345

    cons_loss = compute_structured_consistency_loss(
        out["seg_logits"], out["start_logits"], out["end_logits"], out["presence_logits"],
        starts, last_b, ind,
    )
    dice = soft_dice_loss(out["seg_logits"], torch.stack([ds[0]["mask"], ds[1]["mask"]], dim=0))
    assert torch.isfinite(cons_loss) and torch.isfinite(dice)
    cons_loss.backward()
    # Gradients from consistency loss must reach ALL 4 heads
    for head_param in (model.head.weight, model.start_pos_head.weight, model.end_pos_head.weight):
        assert head_param.grad is not None and float(head_param.grad.abs().sum()) > 0.0

    # Structured decoder test (standalone unknown-length & known-length)
    preds = predict_all_heads(model, tokens)
    dec_unknown = decode_structured_intervals(
        preds["seg_probs"], preds["start_logits"], preds["end_logits"], preds["presence_probs"]
    )
    assert len(dec_unknown) == 2
    assert dec_unknown[0]["conditional_length"] in (6, 15, 21)
    assert 0 <= dec_unknown[0]["conditional_start"] < dec_unknown[0]["conditional_end"] <= 128

    dec_known = decode_structured_intervals(
        preds["seg_probs"], preds["start_logits"], preds["end_logits"], preds["presence_probs"],
        known_motif_lengths=[6, 6],
    )
    assert dec_known[0]["known_length_start_probs"].shape == (123,)
    assert np.isclose(dec_known[0]["known_length_start_probs"].sum(), 1.0, atol=1e-6)

    # Checkpoint save/load round-trip
    ckpt = tmp_path / "v9.pt"
    torch.save({"model_state_dict": model.state_dict(), "model_config": dict(model.config)}, ckpt)
    loaded, _ = load_transformer_checkpoint(ckpt)
    preds2 = predict_all_heads(loaded, tokens)
    np.testing.assert_allclose(preds["seg_probs"], preds2["seg_probs"], atol=1e-6)
    np.testing.assert_allclose(preds["start_logits"], preds2["start_logits"], atol=1e-6)


def test_resume_training_and_nested_bio_extension(tmp_path: Path) -> None:
    from src.scaled_dataset import extend_biological_dataset_nested
    from src.training import train_transformer

    base_csv = tmp_path / "base_bio.csv"
    ext_csv = tmp_path / "ext_bio.csv"
    df_base, _ = build_biological_dataset(n_total=20, output_csv=base_csv, split_name="train", seed=101)
    df_ext, meta_ext = extend_biological_dataset_nested(base_csv, target_total=35, output_csv=ext_csv, seed=102)
    assert len(df_ext) == 35
    assert df_ext["Sequence"].iloc[:20].tolist() == df_base["Sequence"].tolist()
    assert meta_ext["duplicate_count"] == 0

    ds_tr = MotifSequenceDataset(df=df_ext.iloc[:25].reset_index(drop=True), augment_rc=False)
    ds_va = MotifSequenceDataset(df=df_ext.iloc[25:].reset_index(drop=True), augment_rc=False)
    m_cfg = dict(
        vocab_size=5, seq_length=128, d_model=16, n_heads=2, n_layers=1, d_ff=32,
        dropout=0.0, tokenization="1mer", use_relative_bias=False, use_structured_heads=True,
    )
    t_cfg = dict(
        batch_size=8, max_epochs=2, learning_rate=1e-3, early_stopping_patience=5,
        seed=42, lr_scheduler="warmup_cosine", seg_loss_type="weighted_bce_dice", use_amp=False,
    )
    ckpt_best = tmp_path / "best.pt"
    ckpt_last = tmp_path / "last.pt"
    res_dir = tmp_path / "res"

    out1 = train_transformer(ds_tr, ds_va, m_cfg, t_cfg, torch.device("cpu"), ckpt_best, res_dir, ckpt_last, resume=True)
    assert ckpt_best.exists() and ckpt_last.exists()
    last_state = torch.load(ckpt_last, map_location="cpu", weights_only=False)
    assert last_state["completed"] is True
    assert "optimizer_state_dict" in last_state and "rng_state" in last_state and "dataset_hash" in last_state

    # Calling again with resume=True on a completed run must skip immediately
    out2 = train_transformer(ds_tr, ds_va, m_cfg, t_cfg, torch.device("cpu"), ckpt_best, res_dir, ckpt_last, resume=True)
    assert out2.get("resumed_completed") is True

    # Extending max_epochs=3 on an incomplete last checkpoint resumes cleanly from epoch 3
    last_state["completed"] = False
    torch.save(last_state, ckpt_last)
    t_cfg_ext = dict(t_cfg, max_epochs=3)
    out3 = train_transformer(ds_tr, ds_va, m_cfg, t_cfg_ext, torch.device("cpu"), ckpt_best, res_dir, ckpt_last, resume=True)
    assert out3["config"]["epochs_completed"] == 3
