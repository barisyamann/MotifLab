"""Unit tests for visualization helpers and variable-length M5_V10 inference."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dna_utils import integer_encode
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT, extract_transformer_priors
from src.jaspar_loader import load_jaspar_profile
from src.models.transformer import load_transformer_checkpoint
from src.visualization import plot_attention_heatmap, plot_position_scores, plot_sequence_logo


def test_plot_sequence_logo_and_position_scores():
    prof = load_jaspar_profile("data/jaspar/MA0058.4.jaspar")
    fig1 = plot_sequence_logo(prof.ppm, title="MAX Test Logo")
    assert fig1 is not None
    plt.close(fig1)

    seg = np.linspace(0.05, 0.95, 128)
    start_p = np.ones(123) / 123.0
    fig2 = plot_position_scores(128, seg, start_p, pred_interval=(40, 46), true_interval=(40, 46))
    assert fig2 is not None
    plt.close(fig2)


def test_plot_attention_heatmap_and_variable_length_forward():
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    model.eval()

    # Verify relative-only M5_V10 runs cleanly on L = 64, 128, 256, 512 without retraining
    rng = np.random.default_rng(7)
    bases = np.array(["A", "C", "G", "T"])
    for L in (64, 128, 256, 512):
        seq = "".join(rng.choice(bases, size=L).tolist())
        pri = extract_transformer_priors([seq], 15, model, device="cpu")
        assert pri["seg_probs"].shape == (1, L)
        assert pri["prior_probs"][0].shape == (L - 15 + 1,)
        assert np.isclose(pri["prior_probs"][0].sum(), 1.0, atol=1e-6)

    tok = torch.from_numpy(integer_encode("ACGT" * 32)).unsqueeze(0).long()
    with torch.no_grad():
        out = model.forward_outputs(tok, return_attention=True)
    fig = plot_attention_heatmap(out["attentions"][-1][0].cpu().numpy(), pred_interval=(20, 35))
    assert fig is not None
    plt.close(fig)
