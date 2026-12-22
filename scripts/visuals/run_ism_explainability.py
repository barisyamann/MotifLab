"""Run In-Silico Mutagenesis (ISM) explainability analysis on real ENCODE MAX, CTCF, REST
peaks and held-out test positives, comparing ISM per-position causal importance against
JASPAR Information Content (bits).

Saves:
    - results/explainability/ism_summary.json
    - results/explainability/ism_real_encode_panels.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classical.pwm import compute_background_probabilities, ppm_to_pwm, scan_sequence_pwm
from src.explainability import BASES, compute_in_silico_mutagenesis
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.jaspar_loader import compute_information_content, load_jaspar_profile
from src.models.transformer import load_transformer_checkpoint

OUT_DIR = PROJECT_ROOT / "results" / "explainability"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TF_JASPAR = {"MAX": "MA0058.4", "CTCF": "MA0139.2", "REST": "MA0138.2"}
TFS = ["MAX", "CTCF", "REST"]


def main() -> None:
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    enc_df = pd.read_csv(PROJECT_ROOT / "data" / "encode" / "encode_dataset.csv")
    enc_bg = compute_background_probabilities(enc_df["Sequence"].tolist())
    profiles = {
        tf: load_jaspar_profile(PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar")
        for tf, jid in TF_JASPAR.items()
    }

    summary = {}
    fig, axes = plt.subplots(3, 2, figsize=(14.5, 9.2), dpi=150)

    for row_idx, tf in enumerate(TFS):
        prof = profiles[tf]
        w = int(prof.ppm.shape[1])
        ic_ref = compute_information_content(prof.ppm)
        ref_pwm = ppm_to_pwm(prof.ppm, enc_bg)

        sub = enc_df[enc_df["TF_Name"] == tf].reset_index(drop=True)
        # Pick top-10 strongest JASPAR-matching real ENCODE peaks for ISM-vs-IC correlation
        scored = []
        for idx, r in sub.iterrows():
            hit = scan_sequence_pwm(str(r["Sequence"]), ref_pwm, scan_reverse_complement=True)
            scored.append((float(hit["best_score"]), str(r["Sequence_ID"]), str(r["Sequence"]), int(hit["best_start"]), int(hit["best_end"]), str(hit["best_strand"])))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_k = scored[:10]

        ic_corrs = []
        inside_vs_outside_ratios = []
        example_ism = None
        example_meta = None

        for rank, (sc, sid, seq, s, e, strand) in enumerate(top_k):
            ism = compute_in_silico_mutagenesis(seq, model, target_interval=(s, e), device="cpu")
            imp = ism["importance"]
            in_imp = imp[s:e]
            # Orient motif importance to forward JASPAR direction
            in_imp_aligned = in_imp[::-1] if strand == "-" else in_imp
            out_mask = np.ones(len(seq), dtype=bool)
            out_mask[s:e] = False
            ratio = float(np.mean(np.abs(in_imp)) / max(float(np.mean(np.abs(imp[out_mask]))), 1e-8))
            inside_vs_outside_ratios.append(ratio)

            if np.std(in_imp_aligned) > 1e-12 and np.std(ic_ref) > 1e-12:
                r_ic = float(np.corrcoef(in_imp_aligned, ic_ref)[0, 1])
                ic_corrs.append(r_ic)

            if rank == 0:
                example_ism = ism
                example_meta = (sid, s, e, strand, in_imp_aligned)

        summary[tf] = {
            "n_real_encode_peaks_analyzed": len(top_k),
            "mean_ism_vs_jaspar_ic_pearson_r": round(float(np.mean(ic_corrs)), 4) if ic_corrs else None,
            "mean_motif_vs_flank_importance_ratio": round(float(np.mean(inside_vs_outside_ratios)), 2),
            "example_sequence_id": example_meta[0],
            "example_motif_interval": [example_meta[1], example_meta[2]],
            "example_strand": example_meta[3],
        }

        # Left panel: full-sequence ISM importance profile showing sharp causal peak at motif
        sid, s, e, strand, in_imp_aligned = example_meta
        ax_l = axes[row_idx, 0]
        ax_l.bar(range(128), example_ism["importance"], color="#2c3e50", width=0.9)
        ax_l.axvspan(s, e, color="#2ecc71", alpha=0.28, label=f"Motif [{s}, {e}) ({strand})")
        ax_l.set_title(f"{tf} ({sid}) — Full-Sequence ISM Causal Importance (Motif/Flank = {summary[tf]['mean_motif_vs_flank_importance_ratio']:.1f}x)")
        ax_l.set_xlabel("Sequence Position (bp)"); ax_l.set_ylabel("Mean Score Drop on Mutation")
        ax_l.legend(fontsize=8); ax_l.grid(axis="y", alpha=0.25)

        # Right panel: zoomed motif ISM delta heatmap (4 x W) + JASPAR IC overlay
        ax_r = axes[row_idx, 1]
        dm = example_ism["delta_matrix"][:, s:e]
        if strand == "-":
            # Reverse complement the 4xW delta matrix to match forward JASPAR orientation
            dm = dm[[3, 2, 1, 0], ::-1]
        vmax = max(float(np.max(np.abs(dm))), 1e-3)
        im = ax_r.imshow(dm, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax_r.set_yticks(range(4)); ax_r.set_yticklabels(BASES)
        ax_r.set_xticks(range(w)); ax_r.set_xticklabels(list(prof.consensus), fontsize=8, fontweight="bold")
        ax_r.set_title(f"{tf} — Zoomed ISM Mutation Matrix (ISM vs JASPAR IC r = {summary[tf]['mean_ism_vs_jaspar_ic_pearson_r']:.3f})")
        ax_r.set_xlabel("JASPAR Consensus Position")
        fig.colorbar(im, ax=ax_r, fraction=0.046, pad=0.04, label="Delta Score")

    fig.suptitle("In-Silico Mutagenesis (ISM) Explainability on Real Human ENCODE Peaks (M5_V10_D3_BIO)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "ism_real_encode_panels.png", dpi=150)
    plt.close(fig)
    (OUT_DIR / "ism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=== IN-SILICO MUTAGENESIS (ISM) ON REAL ENCODE PEAKS ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
