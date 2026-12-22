"""Generate publication-quality Sequence Logos (JASPAR vs M6 on Real ENCODE),
M5_V10 Local/Global Attention Heatmap, and Variable-Length (64, 128, 256, 512 bp)
Zero-Retraining Generalization Evaluation.

Saves:
    - results/final_benchmark/plots/sequence_logos_jaspar_vs_m6_encode.png
    - results/final_benchmark/plots/v10_attention_heatmap_example.png
    - results/audit/variable_length_generalization.csv
    - results/audit/plots/audit_variable_length.png
"""

from __future__ import annotations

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
import torch

from src.classical.pwm import compute_background_probabilities
from src.dna_utils import create_motif_mask, integer_encode
from src.evaluation import compare_ppms, evaluate_localization, reverse_complement_ppm
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.jaspar_loader import load_jaspar_profile, sample_motif_from_ppm
from src.models.transformer import load_transformer_checkpoint
from src.visualization import plot_attention_heatmap, plot_sequence_logo

TF_JASPAR = {"MAX": "MA0058.4", "CTCF": "MA0139.2", "REST": "MA0138.2"}
TFS = ["MAX", "CTCF", "REST"]


def main() -> None:
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    model.eval()
    profiles = {
        tf: load_jaspar_profile(PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar")
        for tf, jid in TF_JASPAR.items()
    }

    # 1. Side-by-side JASPAR Reference vs M6-Discovered on Real ENCODE Sequence Logos
    enc_df = pd.read_csv(PROJECT_ROOT / "data" / "encode" / "encode_dataset.csv")
    enc_bg = compute_background_probabilities(enc_df["Sequence"].tolist())

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 7.8), dpi=150)
    for row_idx, tf in enumerate(TFS):
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        sub = enc_df[enc_df["TF_Name"] == tf].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        res = transformer_guided_gibbs(
            seqs, w, model=model, iterations=800, restarts=3, seed=42,
            prior_weight=1.0, background_probs=enc_bg, both_strands=True,
        )
        disc_ppm = res["PPM"]
        sim = compare_ppms(disc_ppm, ref_ppm, min_overlap_fraction=0.80)
        # Orient discovered PPM to match JASPAR forward strand for clean visual comparison
        aligned_ppm = reverse_complement_ppm(disc_ppm) if sim["best_orientation"] == "-" else disc_ppm

        plot_sequence_logo(ref_ppm, title=f"{tf} — JASPAR Reference ({TF_JASPAR[tf]}, {w} bp)", ax=axes[row_idx, 0])
        plot_sequence_logo(
            aligned_ppm,
            title=f"{tf} — M6 Discovered on Real ENCODE (r={sim['pearson_r']:.4f}, orient={sim['best_orientation']})",
            ax=axes[row_idx, 1],
        )

    fig.suptitle("MotifLab Sequence Logos: JASPAR Reference vs. M6 De Novo Discovery on Real ENCODE (GRCh38)", fontsize=12)
    fig.tight_layout()
    logo_path = PROJECT_ROOT / "results" / "final_benchmark" / "plots" / "sequence_logos_jaspar_vs_m6_encode.png"
    fig.savefig(logo_path, dpi=150)
    plt.close(fig)
    print(f"Saved sequence logos to {logo_path}")

    # 2. M5_V10 Local vs Global Attention Heatmap on a held-out CTCF test example
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_test.csv")
    ctcf_row = test_df[(test_df["Is_Positive"] == 1) & (test_df["TF_Name"] == "CTCF") & (test_df["Mutation_Rate"] == 0.0)].iloc[0]
    seq = str(ctcf_row["Sequence"])
    ts, te = int(ctcf_row["Motif_Start"]), int(ctcf_row["Motif_End"])
    tok = torch.from_numpy(integer_encode(seq)).unsqueeze(0).long()
    with torch.no_grad():
        out = model.forward_outputs(tok, return_attention=True)
    # Last encoder layer attention: shape (1, H, L, L)
    attn_last = out["attentions"][-1][0].cpu().numpy()
    fig_attn = plot_attention_heatmap(
        attn_last,
        pred_interval=(ts, te),
        title=f"M5_V10_D3_BIO Layer 3 Attention — Held-Out CTCF ({ctcf_row['Sequence_ID']}, true motif [{ts}, {te}))",
    )
    attn_path = PROJECT_ROOT / "results" / "final_benchmark" / "plots" / "v10_attention_heatmap_example.png"
    fig_attn.savefig(attn_path, dpi=150)
    plt.close(fig_attn)
    print(f"Saved attention heatmap to {attn_path}")

    # 3. Variable DNA Sequence Length Generalization (64, 128, 256, 512 bp — ZERO retraining!)
    rng = np.random.default_rng(2026)
    bases = np.array(["A", "C", "G", "T"])
    lengths = [64, 128, 256, 512]
    n_per_tf = 40
    varlen_rows = []

    for L in lengths:
        for tf in TFS:
            ref_ppm = profiles[tf].ppm
            w = int(ref_ppm.shape[1])
            seqs, t_starts, t_ends = [], [], []
            for _ in range(n_per_tf):
                bg_seq = "".join(rng.choice(bases, size=L).tolist())
                motif = sample_motif_from_ppm(ref_ppm, rng)
                s = int(rng.integers(2, L - w - 2))
                seq_i = bg_seq[:s] + motif + bg_seq[s + w :]
                seqs.append(seq_i)
                t_starts.append(s)
                t_ends.append(s + w)

            pri = extract_transformer_priors(seqs, w, model, device="cpu")
            m5_starts = list(pri["top1_starts"])
            h_res = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=300, restarts=2, seed=42, prior_weight=1.0)
            m6_starts = [int(p["Predicted_Start"]) for p in h_res["predictions"]]

            t_masks = np.stack([create_motif_mask(L, s, e) for s, e in zip(t_starts, t_ends)])
            for m_name, p_starts in [("M5_V10_D3_BIO", m5_starts), ("M6_Guided_Gibbs", m6_starts)]:
                p_masks = np.stack([create_motif_mask(L, s, s + w) for s in p_starts])
                loc = evaluate_localization(t_masks, p_masks)
                varlen_rows.append({
                    "Seq_Length": L,
                    "TF_Name": tf,
                    "Method": m_name,
                    "Base_F1": round(float(loc["base_level_all"]["f1"]), 4),
                    "Exact_Start": round(float(np.mean([ps == ts for ps, ts in zip(p_starts, t_starts)])), 4),
                    "All_MAE": round(float(np.mean([abs(ps - ts) for ps, ts in zip(p_starts, t_starts)])), 3),
                })

    vl_df = pd.DataFrame(varlen_rows)
    vl_csv = PROJECT_ROOT / "results" / "audit" / "variable_length_generalization.csv"
    vl_df.to_csv(vl_csv, index=False)
    vl_agg = vl_df.groupby(["Seq_Length", "Method"], as_index=False)[["Base_F1", "Exact_Start", "All_MAE"]].mean()
    print("\n=== VARIABLE DNA LENGTH GENERALIZATION (Zero Retraining, Trained ONLY on L=128) ===")
    print(vl_agg.to_string(index=False))

    fig_vl, ax = plt.subplots(figsize=(8.5, 4.5), dpi=150)
    for m_name, col, mk in [("M5_V10_D3_BIO", "#3498db", "o"), ("M6_Guided_Gibbs", "#2ecc71", "D")]:
        sub_v = vl_agg[vl_agg["Method"] == m_name].sort_values("Seq_Length")
        ax.plot(sub_v["Seq_Length"], sub_v["Exact_Start"], marker=mk, color=col, lw=2.2, label=m_name)
    ax.axvline(128, color="gray", ls="--", lw=1.0, label="Training Length (128 bp)")
    ax.set_xticks(lengths)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("DNA Sequence Length (bp)")
    ax.set_ylabel("Exact Start Accuracy")
    ax.set_title("Zero-Retraining Variable-Length Generalization (64–512 bp, Relative-Only PE)")
    ax.grid(alpha=0.3); ax.legend()
    fig_vl.tight_layout()
    fig_vl.savefig(PROJECT_ROOT / "results" / "audit" / "plots" / "audit_variable_length.png", dpi=150)
    plt.close(fig_vl)


if __name__ == "__main__":
    main()
