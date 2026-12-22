"""Visualization utilities for MotifLab: Information-Content Sequence Logos,
per-base motif position scores, and M5_V10 local/global attention heatmaps.

Implemented from scratch using NumPy and Matplotlib (no external logo libraries).
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
import numpy as np

from src.jaspar_loader import compute_information_content

DNA_ALPHABET = ("A", "C", "G", "T")
DNA_COLORS = {
    "A": "#2ca02c",  # green
    "C": "#1f77b4",  # blue
    "G": "#ff7f0e",  # orange
    "T": "#d62728",  # red
}


def plot_sequence_logo(
    ppm: np.ndarray,
    *,
    title: str = "Motif Sequence Logo",
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Render a Shannon Information Content DNA sequence logo from a ``(4, W)`` PPM.

    Column total height is ``IC(j) = 2 + sum_b PPM(b, j) * log2(PPM(b, j))`` bits,
    and each nucleotide ``b`` has height ``PPM(b, j) * IC(j)``, stacked from
    smallest to largest probability.
    """
    ppm_arr = np.asarray(ppm, dtype=np.float64)
    if ppm_arr.ndim != 2 or ppm_arr.shape[0] != 4 or ppm_arr.shape[1] < 1:
        raise ValueError(f"Expected PPM of shape (4, W), got {ppm_arr.shape}.")

    # Normalize columns defensively
    col_sums = np.maximum(ppm_arr.sum(axis=0, keepdims=True), 1e-12)
    ppm_norm = ppm_arr / col_sums
    ic = compute_information_content(ppm_norm)  # shape (W,)
    width = ppm_norm.shape[1]

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(4.5, 0.45 * width), 2.4), dpi=150)
    else:
        fig = ax.figure

    fp = FontProperties(family="DejaVu Sans", weight="bold")
    glyph_cache: dict[str, tuple[TextPath, float, float, float, float]] = {}
    for base in DNA_ALPHABET:
        tp = TextPath((0, 0), base, size=1.0, prop=fp)
        bb = tp.get_extents()
        glyph_cache[base] = (tp, bb.x0, bb.y0, bb.width, bb.height)

    for col in range(width):
        heights = ppm_norm[:, col] * float(ic[col])
        order = np.argsort(heights)
        y_cursor = 0.0
        for base_idx in order:
            h = float(heights[base_idx])
            if h < 0.02:
                continue
            base = DNA_ALPHABET[int(base_idx)]
            tp, x0, y0, gw, gh = glyph_cache[base]
            sx = 0.90 / max(gw, 1e-6)
            sy = h / max(gh, 1e-6)
            transform = (
                Affine2D()
                .translate(-x0, -y0)
                .scale(sx, sy)
                .translate(col + 0.55, y_cursor)
                + ax.transData
            )
            patch = PathPatch(tp, facecolor=DNA_COLORS[base], edgecolor="none", transform=transform)
            ax.add_patch(patch)
            y_cursor += h

    ax.set_xlim(0.4, width + 0.6)
    ax.set_ylim(0.0, 2.05)
    ax.set_xticks(range(1, width + 1))
    ax.set_xlabel("Motif Position (1-based)")
    ax.set_ylabel("Bits (IC)")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    return fig


def plot_position_scores(
    seq_length: int,
    seg_probs: np.ndarray,
    start_probs: np.ndarray | None = None,
    *,
    pred_interval: tuple[int, int] | None = None,
    true_interval: tuple[int, int] | None = None,
    title: str = "Per-Base Motif Probability & Start Prior",
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Plot per-nucleotide segmentation probability and optional candidate-start prior."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10.5, 3.2), dpi=150)
    else:
        fig = ax.figure

    x = np.arange(seq_length)
    ax.plot(x, np.asarray(seg_probs, dtype=np.float64), color="#1f77b4", lw=1.8, label="Segmentation Prob P(motif | pos)")

    if start_probs is not None:
        sp = np.asarray(start_probs, dtype=np.float64)
        # Scale start prior for visual overlay on [0, 1] axis
        sp_scaled = sp / max(float(sp.max()), 1e-12)
        ax.plot(np.arange(len(sp)), sp_scaled, color="#ff7f0e", lw=1.4, ls="--", label="Start Prior (peak-normalized)")

    if true_interval is not None:
        ts, te = true_interval
        ax.axvspan(ts, te, color="#2ca02c", alpha=0.22, label=f"True Motif [{ts}, {te})")

    if pred_interval is not None:
        ps, pe = pred_interval
        ax.axvspan(ps, pe, color="#d62728", alpha=0.18, hatch="//", label=f"Predicted [{ps}, {pe})")

    ax.set_xlim(0, seq_length - 1)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("Sequence Position (0-based bp)")
    ax.set_ylabel("Probability / Normalized Score")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    return fig


def plot_attention_heatmap(
    attn_matrix: np.ndarray,
    *,
    pred_interval: tuple[int, int] | None = None,
    title: str = "M5_V10 Self-Attention Weights (Local vs Global Heads)",
) -> plt.Figure:
    """Plot local-head mean vs. global-head mean attention heatmaps from a ``(H, L, L)`` tensor.

    Note: Attention weights illustrate learned token-to-token routing and should NOT be
    interpreted as direct proof of biological causality.
    """
    arr = np.asarray(attn_matrix, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected attention matrix of shape (H, L, L), got {arr.shape}.")
    n_heads, seq_len, _ = arr.shape

    # In M5_V10: first 4 heads are local (radius 24), last 2 heads are global
    if n_heads >= 6:
        panels = [
            ("Local Heads Mean (Heads 0–3, r=24)", arr[:4].mean(axis=0)),
            ("Global Heads Mean (Heads 4–5)", arr[4:].mean(axis=0)),
        ]
    else:
        panels = [(f"All {n_heads} Heads Mean", arr.mean(axis=0))]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.8), dpi=150)
    if len(panels) == 1:
        axes = [axes]

    for ax, (ptitle, mat) in zip(axes, panels):
        im = ax.imshow(mat, cmap="viridis", aspect="auto", origin="upper")
        if pred_interval is not None:
            ps, pe = pred_interval
            ax.axvline(ps, color="white", ls="--", lw=0.8)
            ax.axvline(pe, color="white", ls="--", lw=0.8)
            ax.axhline(ps, color="white", ls="--", lw=0.8)
            ax.axhline(pe, color="white", ls="--", lw=0.8)
        ax.set_title(ptitle, fontsize=10)
        ax.set_xlabel("Key Position (bp)")
        ax.set_ylabel("Query Position (bp)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
