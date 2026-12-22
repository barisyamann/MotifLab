"""Expanded Real Biological ENCODE K562 GRCh38 Benchmark (2,000 peaks across 5 Human TFs).

Evaluates M1–M6 (including M6a init-only vs M6 beta=1.0) separately on:
  - 3 Trained TF families (MAX, CTCF, REST — 400 real peaks each = 1,200 seqs)
  - 2 Genuinely UNSEEN TF families (YY1, GABPA — 400 real peaks each = 800 seqs)

Saves:
  - results/encode_expanded/encode_expanded_benchmark.csv
  - results/encode_expanded/encode_expanded_summary.json
  - results/encode_expanded/plots/encode_5tf_comparison.png
  - results/encode_expanded/plots/encode_5tf_sequence_logos.png
"""

from __future__ import annotations

import json
import sys
import time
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
from src.classical.kmer import run_kmer_analysis
from src.classical.pwm import (
    compute_background_probabilities,
    ppm_to_pwm,
    scan_sequence_pwm,
)
from src.evaluation import (
    compare_ppms,
    expected_uniform_summit_distance,
    motif_coverage,
    relative_score_threshold,
    reverse_complement_ppm,
    summarize_summit_distances,
    summit_distances,
)
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.jaspar_loader import load_jaspar_profile, ppm_to_consensus
from src.models.transformer import load_transformer_checkpoint
from src.visualization import plot_sequence_logo

DATA_DIR = PROJECT_ROOT / "data" / "encode_expanded"
OUT_DIR = PROJECT_ROOT / "results" / "encode_expanded"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TFS = ["MAX", "CTCF", "REST", "YY1", "GABPA"]


def dinuc_shuffle(seq: str, rng: np.random.Generator) -> str:
    s = seq.upper()
    for _ in range(20):
        edges: dict[str, list[str]] = {b: [] for b in "ACGTN"}
        for i in range(len(s) - 1):
            edges[s[i]].append(s[i + 1])
        for b in edges:
            rng.shuffle(edges[b])
        stack, path = [s[0]], []
        while stack:
            v = stack[-1]
            if edges[v]:
                stack.append(edges[v].pop())
            else:
                path.append(stack.pop())
        if len(path) == len(s):
            return "".join(reversed(path))
    arr = list(s)
    rng.shuffle(arr)
    return "".join(arr)


def main() -> None:
    enc_df = pd.read_csv(DATA_DIR / "encode_dataset.csv")
    jmeta = json.loads((DATA_DIR / "jaspar" / "jaspar_expanded_metadata.json").read_text())
    profiles = {
        tf: load_jaspar_profile(DATA_DIR / "jaspar" / f"{jmeta[tf]['jaspar_id']}.jaspar")
        for tf in TFS
    }
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    enc_bg = compute_background_probabilities(enc_df["Sequence"].tolist())

    rng_s = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    m6_ppms_for_logo: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}

    for tf in TFS:
        sub = enc_df[enc_df["TF_Name"] == tf].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        seen = bool(jmeta[tf]["seen_during_transformer_training"])
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        ref_pwm = ppm_to_pwm(ref_ppm, enc_bg)
        summit_off = np.full(len(seqs), 64.0, dtype=np.float64)
        unif_d = expected_uniform_summit_distance(128, w, 64.0)
        dinuc_shuf = [dinuc_shuffle(s, rng_s) for s in seqs]

        # 4 sweeps = 4 * N iterations (e.g. 1600 for N=400)
        n_iters = 4 * len(seqs)

        t0 = time.perf_counter()
        k_res = run_kmer_analysis(seqs, k=w, sequence_ids=ids)
        rt_k = time.perf_counter() - t0
        k_starts = [int(p["Predicted_Start"]) if int(p["Predicted_Start"]) >= 0 else 0 for p in k_res["predictions"]]

        t0 = time.perf_counter()
        m2_starts = [int(scan_sequence_pwm(s, ref_pwm, scan_reverse_complement=True)["best_start"]) for s in seqs]
        rt_m2 = time.perf_counter() - t0

        g_res = gibbs_sampling(seqs, w, iterations=n_iters, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        e_res = expectation_maximization(seqs, w, max_iterations=50, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)

        pri = extract_transformer_priors(seqs, w, model, device="cpu")
        h0_res = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=n_iters, restarts=3, seed=42, prior_weight=0.0, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        h_res = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=n_iters, restarts=3, seed=42, prior_weight=1.0, sequence_ids=ids, background_probs=enc_bg, both_strands=True)

        m6_sim = compare_ppms(h_res["PPM"], ref_ppm, min_overlap_fraction=0.80)
        m6_ppms_for_logo[tf] = (h_res["PPM"], m6_sim)

        for m_name, starts, ppm, pwm, cons, rt in [
            ("M1_Kmer", k_starts, None, None, k_res["Consensus_Motif"], rt_k),
            ("M2_JASPAR_PWM_Ref", m2_starts, ref_ppm, ref_pwm, ppm_to_consensus(ref_ppm), rt_m2),
            ("M3_Standard_Gibbs", [int(p["Predicted_Start"]) for p in g_res["predictions"]], g_res["PPM"], g_res["PWM"], g_res["Consensus_Motif"], float(g_res["Runtime"])),
            ("M4_EM", [int(p["Predicted_Start"]) for p in e_res["predictions"]], e_res["PPM"], e_res["PWM"], e_res["Consensus_Motif"], float(e_res["Runtime"])),
            ("M5_V10_D3_BIO", list(pri["top1_starts"]), None, None, "N/A (per-seq)", float(pri["inference_runtime"])),
            ("M6a_InitOnly_Gibbs", [int(p["Predicted_Start"]) for p in h0_res["predictions"]], h0_res["PPM"], h0_res["PWM"], h0_res["Consensus_Motif"], float(h0_res["Runtime"])),
            ("M6_Guided_Gibbs", [int(p["Predicted_Start"]) for p in h_res["predictions"]], h_res["PPM"], h_res["PWM"], h_res["Consensus_Motif"], float(h_res["Runtime"])),
        ]:
            sim = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80) if ppm is not None else None
            sd = summit_distances(starts, [s + w for s in starts], summit_off)
            ssum = summarize_summit_distances(sd, within=(10, 20))
            cov_r, cov_d = None, None
            if pwm is not None:
                thr75 = relative_score_threshold(pwm, relative=0.75)
                cov_r = float(motif_coverage([float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in seqs], thr75))
                cov_d = float(motif_coverage([float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in dinuc_shuf], thr75))
            rows.append({
                "TF_Name": tf,
                "Seen_In_Training": seen,
                "N_Peaks": len(seqs),
                "Motif_Length": w,
                "Method": m_name,
                "Consensus": cons,
                "JASPAR_r": round(float(sim["pearson_r"]), 4) if (sim and sim["pearson_r"] is not None) else None,
                "Orientation": sim["best_orientation"] if sim else None,
                "Shift": int(sim["best_shift"]) if (sim and sim["best_shift"] is not None) else None,
                "Median_Summit_Dist_bp": round(float(ssum["median"]), 2),
                "Uniform_Random_Dist_bp": round(float(unif_d), 2),
                "Within_20bp_Rate": round(float(ssum["within_20bp_rate"]), 4),
                "Real_Cov_75pct": round(cov_r, 4) if cov_r is not None else None,
                "DinucShuf_Cov_75pct": round(cov_d, 4) if cov_d is not None else None,
                "Runtime_s": round(rt, 3),
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "encode_expanded_benchmark.csv", index=False)
    (OUT_DIR / "encode_expanded_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    print("=== EXPANDED REAL ENCODE K562 GRCh38 BENCHMARK (2,000 peaks across 5 Human TFs) ===")
    print(res_df[["TF_Name", "Seen_In_Training", "Method", "Consensus", "JASPAR_r", "Median_Summit_Dist_bp", "Within_20bp_Rate", "Real_Cov_75pct", "DinucShuf_Cov_75pct"]].to_string(index=False))

    # Plot 1: 5-TF JASPAR r & Summit Distance comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2), dpi=150)
    piv_r = res_df.dropna(subset=["JASPAR_r"]).pivot(index="TF_Name", columns="Method", values="JASPAR_r").reindex(TFS)
    piv_r.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].axvline(2.5, color="red", ls="--", lw=1.2)
    axes[0].set_title("Expanded Real ENCODE (2,000 peaks): JASPAR PPM Similarity (r)\nLeft: 3 Trained TFs | Right: 2 Unseen TFs")
    axes[0].set_ylabel("Pearson r"); axes[0].set_ylim(0, 1.08); axes[0].grid(axis="y", alpha=0.3)

    piv_d = res_df.pivot(index="TF_Name", columns="Method", values="Median_Summit_Dist_bp").reindex(TFS)
    piv_d.plot(kind="bar", ax=axes[1], rot=0)
    axes[1].axvline(2.5, color="red", ls="--", lw=1.2)
    axes[1].axhline(29.0, color="gray", ls=":", lw=1.0, label="Approx. Uniform Random")
    axes[1].set_title("Expanded Real ENCODE (2,000 peaks): Median Summit Distance (bp)")
    axes[1].set_ylabel("Distance from Peak Summit (bp)"); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "encode_5tf_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: 5-TF Sequence Logos (JASPAR Reference vs M6 Discovered)
    fig2, axes2 = plt.subplots(5, 2, figsize=(13.5, 12.0), dpi=150)
    for row_idx, tf in enumerate(TFS):
        ref_ppm = profiles[tf].ppm
        disc_ppm, sim = m6_ppms_for_logo[tf]
        aligned = reverse_complement_ppm(disc_ppm) if sim["best_orientation"] == "-" else disc_ppm
        tag = "Trained TF" if jmeta[tf]["seen_during_transformer_training"] else "UNSEEN TF"
        plot_sequence_logo(ref_ppm, title=f"{tf} [{tag}] — JASPAR ({jmeta[tf]['jaspar_id']})", ax=axes2[row_idx, 0])
        plot_sequence_logo(aligned, title=f"{tf} [{tag}] — M6 on Real ENCODE (r={sim['pearson_r']:.4f})", ax=axes2[row_idx, 1])
    fig2.suptitle("Expanded Real ENCODE (2,000 GRCh38 Peaks): JASPAR Reference vs. M6 Sequence Logos", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(PLOT_DIR / "encode_5tf_sequence_logos.png", dpi=150)
    plt.close(fig2)
    print(f"\nSaved expanded ENCODE results & plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
