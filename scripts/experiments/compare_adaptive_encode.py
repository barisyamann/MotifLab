"""Evaluate M7 (Adaptive Transformer-Guided Gibbs) vs M3, M4, M6a, M6b on:
  1. Held-Out Synthetic Test Positives (360 sequences: MAX, CTCF, REST)
  2. Expanded Real Biological ENCODE K562 GRCh38 (1,900 peaks across 8 Human TFs:
     3 Trained [MAX, CTCF, REST] + 5 Genuinely UNSEEN [YY1, GABPA, ELF1, EGR1, ATF2])

Saves:
  - results/m7_benchmark/m7_synthetic_test.csv
  - results/m7_benchmark/m7_encode_8tf.csv
  - results/m7_benchmark/m7_summary.json
  - results/m7_benchmark/plots/m7_8tf_encode_comparison.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.classical.em import expectation_maximization
from src.classical.gibbs import gibbs_sampling
from src.classical.pwm import compute_background_probabilities
from src.dna_utils import create_motif_mask
from src.evaluation import (
    compare_ppms,
    evaluate_localization,
    summarize_summit_distances,
    summit_distances,
)
from src.hybrid.adaptive_gibbs import adaptive_transformer_guided_gibbs
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.jaspar_loader import load_jaspar_profile
from src.models.transformer import load_transformer_checkpoint

OUT_DIR = PROJECT_ROOT / "results" / "m7_benchmark"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DATA_ENC = PROJECT_ROOT / "data" / "encode_expanded"
TRAINED_TFS = ["MAX", "CTCF", "REST"]
UNSEEN_TFS = ["YY1", "GABPA", "ELF1", "EGR1", "ATF2"]
ALL_8_TFS = TRAINED_TFS + UNSEEN_TFS


def main() -> None:
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    val_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_val.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_test.csv")
    enc_df = pd.read_csv(DATA_ENC / "encode_dataset.csv")
    jmeta = json.loads((DATA_ENC / "jaspar" / "jaspar_expanded_metadata.json").read_text())

    profiles = {
        tf: load_jaspar_profile(DATA_ENC / "jaspar" / f"{jmeta[tf]['jaspar_id']}.jaspar")
        for tf in ALL_8_TFS
    }
    synth_bg = compute_background_probabilities(val_df["Sequence"].tolist())
    enc_bg = compute_background_probabilities(enc_df["Sequence"].tolist())

    # 1. Held-Out Synthetic Test (360 positives)
    synth_rows: list[dict[str, Any]] = []
    for tf in TRAINED_TFS:
        sub = test_df[(test_df["Is_Positive"] == 1) & (test_df["TF_Name"] == tf)].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        t_starts = sub["Motif_Start"].astype(int).tolist()
        t_ends = sub["Motif_End"].astype(int).tolist()
        t_masks = np.stack([create_motif_mask(128, s, e) for s, e in zip(t_starts, t_ends)])

        pri = extract_transformer_priors(seqs, w, model, device="cpu")
        h0 = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=600, restarts=3, seed=42, prior_weight=0.0, sequence_ids=ids, background_probs=synth_bg)
        h1 = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=600, restarts=3, seed=42, prior_weight=1.0, sequence_ids=ids, background_probs=synth_bg)
        h7 = adaptive_transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=600, restarts=3, seed=42, sequence_ids=ids, background_probs=synth_bg)

        for name, res in [("M6a_InitOnly", h0), ("M6b_Guided_b1", h1), ("M7_Adaptive", h7)]:
            starts = [int(p["Predicted_Start"]) for p in res["predictions"]]
            p_masks = np.stack([create_motif_mask(128, s, s + w) for s in starts])
            loc = evaluate_localization(t_masks, p_masks)
            sim = compare_ppms(res["PPM"], ref_ppm, min_overlap_fraction=0.80)
            synth_rows.append({
                "TF_Name": tf, "Method": name,
                "Base_F1": round(float(loc["base_level_all"]["f1"]), 4),
                "Exact_Start": round(float(np.mean([ps == ts for ps, ts in zip(starts, t_starts)])), 4),
                "All_MAE": round(float(np.mean([abs(ps - ts) for ps, ts in zip(starts, t_starts)])), 3),
                "JASPAR_r": round(float(sim["pearson_r"]), 4),
                "Group_Conf": res["Group_Confidence"]["group_confidence"] if "Group_Confidence" in res else None,
                "Beta_Start": res.get("Beta_Start", res.get("Prior_Weight")),
                "Beta_End": res.get("Beta_End", res.get("Prior_Weight")),
            })
    synth_df = pd.DataFrame(synth_rows)
    synth_df.to_csv(OUT_DIR / "m7_synthetic_test.csv", index=False)
    print("=== M7 ON HELD-OUT SYNTHETIC TEST (360 Positives) ===")
    print(synth_df.groupby("Method", as_index=False)[["Base_F1", "Exact_Start", "All_MAE", "JASPAR_r"]].mean().to_string(index=False))

    # 2. Expanded Real Human ENCODE (8 TFs: 3 Trained + 5 Unseen = 1,900 peaks)
    enc_rows: list[dict[str, Any]] = []
    for tf in ALL_8_TFS:
        sub = enc_df[enc_df["TF_Name"] == tf].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        seen = tf in TRAINED_TFS
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        n_iters = 4 * len(seqs)
        summit_off = np.full(len(seqs), 64.0, dtype=np.float64)

        g_res = gibbs_sampling(seqs, w, iterations=n_iters, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        e_res = expectation_maximization(seqs, w, max_iterations=50, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        pri = extract_transformer_priors(seqs, w, model, device="cpu")
        h0 = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=n_iters, restarts=3, seed=42, prior_weight=0.0, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        h1 = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=n_iters, restarts=3, seed=42, prior_weight=1.0, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        h7 = adaptive_transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=n_iters, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)

        for name, res in [
            ("M3_Standard_Gibbs", g_res),
            ("M4_EM", e_res),
            ("M6a_InitOnly", h0),
            ("M6b_Guided_b1", h1),
            ("M7_Adaptive", h7),
        ]:
            starts = [int(p["Predicted_Start"]) for p in res["predictions"]]
            sim = compare_ppms(res["PPM"], ref_ppm, min_overlap_fraction=0.80)
            sd = summit_distances(starts, [s + w for s in starts], summit_off)
            ssum = summarize_summit_distances(sd, within=(10, 20))
            enc_rows.append({
                "TF_Name": tf,
                "Seen_In_Training": seen,
                "N_Peaks": len(seqs),
                "Motif_Length": w,
                "Method": name,
                "Consensus": res["Consensus_Motif"],
                "JASPAR_r": round(float(sim["pearson_r"]), 4) if sim["pearson_r"] is not None else None,
                "Median_Summit_Dist": round(float(ssum["median"]), 2),
                "Within_20bp": round(float(ssum["within_20bp_rate"]), 4),
                "Group_Conf": res["Group_Confidence"]["group_confidence"] if "Group_Confidence" in res else None,
                "Beta_Start": res.get("Beta_Start", res.get("Prior_Weight")),
                "Beta_End": res.get("Beta_End", res.get("Prior_Weight")),
            })

    enc_res_df = pd.DataFrame(enc_rows)
    enc_res_df.to_csv(OUT_DIR / "m7_encode_8tf.csv", index=False)

    print("\n=== M7 ON 8 REAL HUMAN ENCODE TFs (3 Trained + 5 Unseen = 1,900 Peaks) ===")
    print(enc_res_df[["TF_Name", "Seen_In_Training", "Method", "JASPAR_r", "Median_Summit_Dist", "Group_Conf", "Beta_Start", "Beta_End"]].to_string(index=False))

    print("\n=== AGGREGATED MEAN JASPAR r: TRAINED (3 TFs) vs UNSEEN (5 TFs) vs ALL (8 TFs) ===")
    agg_tr = enc_res_df[enc_res_df["Seen_In_Training"]].groupby("Method")["JASPAR_r"].mean()
    agg_un = enc_res_df[~enc_res_df["Seen_In_Training"]].groupby("Method")["JASPAR_r"].mean()
    agg_all = enc_res_df.groupby("Method")["JASPAR_r"].mean()
    summary_tbl = pd.DataFrame({"Trained_3TF_r": agg_tr, "Unseen_5TF_r": agg_un, "All_8TF_r": agg_all}).round(4)
    print(summary_tbl.to_string())

    # Plot
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=150)
    piv = enc_res_df.pivot(index="TF_Name", columns="Method", values="JASPAR_r").reindex(ALL_8_TFS)
    piv[["M3_Standard_Gibbs", "M4_EM", "M6a_InitOnly", "M6b_Guided_b1", "M7_Adaptive"]].plot(kind="bar", ax=ax, rot=0)
    ax.axvline(2.5, color="red", ls="--", lw=1.2)
    ax.set_title("8 Real Human ENCODE TFs (1,900 GRCh38 Peaks): M3 vs M4 vs M6a vs M6b vs M7 Adaptive\nLeft: 3 Trained TFs | Right: 5 Genuinely Unseen TFs")
    ax.set_ylabel("JASPAR PPM Pearson r"); ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "m7_8tf_encode_comparison.png", dpi=150)
    plt.close(fig)

    (OUT_DIR / "m7_summary.json").write_text(
        json.dumps({
            "synthetic_test": synth_rows,
            "encode_8tf": enc_rows,
            "encode_summary_by_regime": summary_tbl.reset_index().to_dict(orient="records"),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved M7 8-TF benchmark to {OUT_DIR}")


if __name__ == "__main__":
    main()
