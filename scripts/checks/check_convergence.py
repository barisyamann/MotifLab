"""Phase 4 (Fair 7-Way Hybrid Ablation on Validation ONLY) & Phase 5 (Gibbs Convergence
and Stability across 5, 10, 20, 50 Sweeps x 5 Seeds 42..46).

Strictly uses ``data/synthetic/synthetic_dataset_val.csv`` ONLY (zero test-split access!).
Saves:
    - results/audit/hybrid_ablation.csv
    - results/audit/convergence_summary.csv
    - results/audit/plots/audit_hybrid_ablation.png
    - results/audit/plots/audit_convergence_sweeps.png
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

from src.classical.gibbs import compute_gibbs_objective, gibbs_sampling
from src.classical.pwm import (
    build_pfm,
    compute_background_probabilities,
    ppm_to_pwm,
    scan_sequence_pwm,
)
from src.dna_utils import create_motif_mask
from src.evaluation import compare_ppms, evaluate_localization
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.jaspar_loader import load_jaspar_profile, pfm_to_ppm
from src.models.transformer import load_transformer_checkpoint

OUT_DIR = PROJECT_ROOT / "results" / "audit"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TF_JASPAR = {"MAX": "MA0058.4", "CTCF": "MA0139.2", "REST": "MA0138.2"}
TFS = ["MAX", "CTCF", "REST"]


def eval_starts(
    df_pos: pd.DataFrame,
    pred_starts: list[int],
    w: int,
    bg: np.ndarray,
    ref_ppm: np.ndarray,
    pseudocount: float = 1.0,
) -> dict[str, float]:
    seq_len = int(df_pos["Sequence_Length"].iloc[0])
    seqs = df_pos["Sequence"].tolist()
    t_starts = df_pos["Motif_Start"].astype(int).tolist()
    t_ends = df_pos["Motif_End"].astype(int).tolist()

    t_masks = np.stack([create_motif_mask(seq_len, s, e) for s, e in zip(t_starts, t_ends)])
    p_masks = np.stack([create_motif_mask(seq_len, s, s + w) for s in pred_starts])
    loc = evaluate_localization(t_masks, p_masks)

    windows = [seq[s : s + w] for seq, s in zip(seqs, pred_starts)]
    pfm = build_pfm(windows)
    ppm = pfm_to_ppm(pfm, pseudocount=pseudocount)
    obj = compute_gibbs_objective(pfm, ppm, bg)
    sim = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80)

    abs_err = [abs(ps - ts) for ps, ts in zip(pred_starts, t_starts)]
    phase_shift_1_3 = float(np.mean([1 <= e <= 3 for e in abs_err]))
    return {
        "f1": float(loc["base_level_all"]["f1"]),
        "iou": float(loc["base_level_all"]["iou"]),
        "macro_pos_iou": float(loc["positive_localization"]["mean_localization_iou"]),
        "exact_start": float(np.mean([e == 0 for e in abs_err])),
        "all_mae": float(np.mean(abs_err)),
        "detection_rate": float(loc["positive_localization"]["motif_detection_rate"]),
        "phase_shift_1_3_rate": phase_shift_1_3,
        "objective": float(obj),
        "jaspar_r": float(sim["pearson_r"]) if sim["pearson_r"] is not None else float("nan"),
        "jaspar_shift": int(sim["best_shift"]) if sim["best_shift"] is not None else 0,
    }


def main() -> None:
    val_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_val.csv")
    profiles = {
        tf: load_jaspar_profile(PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar")
        for tf, jid in TF_JASPAR.items()
    }
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    val_bg = compute_background_probabilities(val_df["Sequence"].tolist())

    pos_dfs = {
        tf: val_df[(val_df["Is_Positive"] == 1) & (val_df["TF_Name"] == tf)].reset_index(drop=True)
        for tf in TFS
    }
    priors_by_tf = {
        tf: extract_transformer_priors(pos_dfs[tf]["Sequence"].tolist(), int(profiles[tf].ppm.shape[1]), model, device="cpu")
        for tf in TFS
    }

    # =========================================================================
    # PHASE 4: FAIR 7-WAY HYBRID ABLATION ON VALIDATION ONLY
    # =========================================================================
    print("=== PHASE 4: FAIR 7-WAY HYBRID ABLATION (Validation ONLY, 600 iters = 5 sweeps, 3 restarts) ===")
    ablation_rows: list[dict[str, Any]] = []
    iters_abl = 600
    restarts_abl = 3
    seed_abl = 42

    def record_ablation(method_name: str, eval_scope: str, per_tf_metrics: dict[str, dict[str, float]], rt_sum: float, notes: str) -> None:
        ablation_rows.append({
            "Method": method_name,
            "Scope": eval_scope,
            "Mean_Base_F1": round(float(np.mean([per_tf_metrics[tf]["f1"] for tf in TFS])), 4),
            "Mean_Macro_Pos_IoU": round(float(np.mean([per_tf_metrics[tf]["macro_pos_iou"] for tf in TFS])), 4),
            "Mean_Exact_Start": round(float(np.mean([per_tf_metrics[tf]["exact_start"] for tf in TFS])), 4),
            "Mean_All_MAE": round(float(np.mean([per_tf_metrics[tf]["all_mae"] for tf in TFS])), 3),
            "Mean_Detection_Rate": round(float(np.mean([per_tf_metrics[tf]["detection_rate"] for tf in TFS])), 4),
            "Mean_Phase_Shift_1_3": round(float(np.mean([per_tf_metrics[tf]["phase_shift_1_3_rate"] for tf in TFS])), 4),
            "Mean_Objective": round(float(np.mean([per_tf_metrics[tf]["objective"] for tf in TFS])), 2),
            "Mean_JASPAR_r": round(float(np.mean([per_tf_metrics[tf]["jaspar_r"] for tf in TFS])), 4),
            "Total_Runtime_s": round(rt_sum, 4),
            "Notes": notes,
        })

    # 1. M3 Standard Random Gibbs
    m3_m, m3_rt = {}, 0.0
    for tf in TFS:
        w = int(profiles[tf].ppm.shape[1])
        r = gibbs_sampling(pos_dfs[tf]["Sequence"].tolist(), w, iterations=iters_abl, restarts=restarts_abl, seed=seed_abl, background_probs=val_bg)
        m3_rt += float(r["Runtime"])
        m3_m[tf] = eval_starts(pos_dfs[tf], [int(p["Predicted_Start"]) for p in r["predictions"]], w, val_bg, profiles[tf].ppm)
    record_ablation("1_M3_Random_Gibbs", "Val_Positives_360", m3_m, m3_rt, "Random init + standard PWM Gibbs")

    # 2. M5 Transformer-Only (Argmax Direct Prior, 0 Gibbs steps)
    m5_m, m5_rt = {}, 0.0
    for tf in TFS:
        w = int(profiles[tf].ppm.shape[1])
        m5_rt += float(priors_by_tf[tf]["inference_runtime"])
        m5_m[tf] = eval_starts(pos_dfs[tf], list(priors_by_tf[tf]["top1_starts"]), w, val_bg, profiles[tf].ppm)
    record_ablation("2_M5_Transformer_Argmax_Only", "Val_Positives_360", m5_m, m5_rt, "Direct Transformer argmax (0 Gibbs updates)")

    # 3. Transformer Probability-Sampling Init-Only (0 Gibbs steps, avg over 5 seeds)
    ps_m, ps_rt = {}, m5_rt
    rng_ps = np.random.default_rng(42)
    for tf in TFS:
        w = int(profiles[tf].ppm.shape[1])
        seed_mets = []
        for _ in range(5):
            sampled = [int(rng_ps.choice(len(p), p=p)) for p in priors_by_tf[tf]["prior_probs"]]
            seed_mets.append(eval_starts(pos_dfs[tf], sampled, w, val_bg, profiles[tf].ppm))
        ps_m[tf] = {k: float(np.mean([sm[k] for sm in seed_mets])) for k in seed_mets[0]}
    record_ablation("3_Transformer_ProbSample_Init_Only", "Val_Positives_360", ps_m, ps_rt, "Sampled from pi_T (0 Gibbs updates, 5-seed mean)")

    # 4. M6a Transformer-Init + Standard Gibbs Updates (beta = 0.0)
    m6a_m, m6a_rt = {}, 0.0
    for tf in TFS:
        w = int(profiles[tf].ppm.shape[1])
        r = transformer_guided_gibbs(pos_dfs[tf]["Sequence"].tolist(), w, precomputed_priors=priors_by_tf[tf],
                                     iterations=iters_abl, restarts=restarts_abl, seed=seed_abl, prior_weight=0.0, background_probs=val_bg)
        m6a_rt += float(r["Runtime"])
        m6a_m[tf] = eval_starts(pos_dfs[tf], [int(p["Predicted_Start"]) for p in r["predictions"]], w, val_bg, profiles[tf].ppm)
    record_ablation("4_M6a_InitOnly_Standard_Gibbs", "Val_Positives_360", m6a_m, m6a_rt, "Transformer init + pure PWM Gibbs (beta=0)")

    # 5. M6 Full Beta-Guided Gibbs (beta = 1.0)
    m6_m, m6_rt, m6_pwms = {}, 0.0, {}
    for tf in TFS:
        w = int(profiles[tf].ppm.shape[1])
        r = transformer_guided_gibbs(pos_dfs[tf]["Sequence"].tolist(), w, precomputed_priors=priors_by_tf[tf],
                                     iterations=iters_abl, restarts=restarts_abl, seed=seed_abl, prior_weight=1.0, background_probs=val_bg)
        m6_rt += float(r["Runtime"])
        m6_pwms[tf] = r["PWM"]
        m6_m[tf] = eval_starts(pos_dfs[tf], [int(p["Predicted_Start"]) for p in r["predictions"]], w, val_bg, profiles[tf].ppm)
    record_ablation("5_M6_Full_BetaGuided_Gibbs", "Val_Positives_360", m6_m, m6_rt, "Transformer init + Bayesian prior Gibbs (beta=1.0)")

    # 6 & 7. M6 With vs Without PresenceGate on Mixed Validation Set (360 pos + 90 neg)
    val_pres = extract_transformer_priors(val_df["Sequence"].tolist(), 6, model, device="cpu")["presence_probs"]
    for use_gate, label in [(False, "6_M6_MixedVal_NoPresenceGate"), (True, "7_M6_MixedVal_WithPresenceGate")]:
        f1s, ious, exacts, neg_fps = [], [], [], []
        for tf in TFS:
            sub_mask = ((val_df["Is_Positive"] == 0) | (val_df["TF_Name"] == tf)).to_numpy()
            sub = val_df[sub_mask].reset_index(drop=True)
            pwm = m6_pwms[tf]
            w = pwm.shape[1]
            t_masks = np.stack([
                create_motif_mask(128, int(r["Motif_Start"]), int(r["Motif_End"]))
                if int(r["Is_Positive"]) == 1 else np.zeros(128, dtype=np.int8)
                for _, r in sub.iterrows()
            ])
            hits = [scan_sequence_pwm(s, pwm, scan_reverse_complement=False) for s in sub["Sequence"].tolist()]
            scores = np.array([float(h["best_score"]) for h in hits])
            starts = [int(h["best_start"]) for h in hits]
            best_f1, best_loc = -1.0, None
            gate_arr = val_pres[sub_mask]
            for thr in np.quantile(scores, np.linspace(0.1, 0.9, 25)):
                p_masks = np.stack([
                    create_motif_mask(128, s, s + w) if (sc >= thr and (not use_gate or g >= 0.10)) else np.zeros(128, dtype=np.int8)
                    for s, sc, g in zip(starts, scores, gate_arr)
                ])
                loc = evaluate_localization(t_masks, p_masks)
                if loc["base_level_all"]["f1"] > best_f1:
                    best_f1 = float(loc["base_level_all"]["f1"])
                    best_loc = loc
            assert best_loc is not None
            f1s.append(float(best_loc["base_level_all"]["f1"]))
            ious.append(float(best_loc["positive_localization"]["mean_localization_iou"]))
            exacts.append(float(best_loc["positive_localization"]["exact_start_accuracy"]))
            neg_fps.append(float(best_loc["negative_analysis"]["false_positive_sequence_rate"]))
        ablation_rows.append({
            "Method": label,
            "Scope": "Val_Mixed_450",
            "Mean_Base_F1": round(float(np.mean(f1s)), 4),
            "Mean_Macro_Pos_IoU": round(float(np.mean(ious)), 4),
            "Mean_Exact_Start": round(float(np.mean(exacts)), 4),
            "Mean_All_MAE": None,
            "Mean_Detection_Rate": None,
            "Mean_Phase_Shift_1_3": None,
            "Mean_Objective": None,
            "Mean_JASPAR_r": None,
            "Total_Runtime_s": round(m6_rt, 4),
            "Notes": f"Mixed val Neg_FP_Rate={np.mean(neg_fps):.4f}",
        })

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(OUT_DIR / "hybrid_ablation.csv", index=False)
    print(abl_df.to_string(index=False))

    # =========================================================================
    # PHASE 5: GIBBS CONVERGENCE & STABILITY (5, 10, 20, 50 SWEEPS x 5 SEEDS)
    # =========================================================================
    print("\n=== PHASE 5: GIBBS CONVERGENCE & STABILITY (5, 10, 20, 50 sweeps x seeds 42..46) ===")
    sweeps_list = [5, 10, 20, 50]
    seeds_list = [42, 43, 44, 45, 46]
    conv_rows: list[dict[str, Any]] = []

    for sweeps in sweeps_list:
        for method_name, mode in [
            ("M3_Standard_Gibbs", "m3"),
            ("M6a_InitOnly_Gibbs", "m6a"),
            ("M6_Guided_Gibbs", "m6"),
        ]:
            for tf in TFS:
                sub = pos_dfs[tf]
                seqs = sub["Sequence"].tolist()
                w = int(profiles[tf].ppm.shape[1])
                n_seq = len(seqs)
                iters = sweeps * n_seq  # exact sweep definition: 1 sweep = N iterations
                t_starts = sub["Motif_Start"].astype(int).tolist()

                init_objs, final_objs = [], []
                init_ious, final_ious = [], []
                init_exacts, final_exacts = [], []
                phase_shifts, degraded_rates, rts = [], [], []

                # Initial Transformer metrics for M6a/M6
                m5_top1 = list(priors_by_tf[tf]["top1_starts"])
                m5_init_eval = eval_starts(sub, m5_top1, w, val_bg, profiles[tf].ppm)

                for s in seeds_list:
                    if mode == "m3":
                        # Capture random initial state for seed s
                        rng_tmp = np.random.default_rng(s)
                        rand_init = [int(rng_tmp.integers(0, 128 - w + 1)) for _ in range(n_seq)]
                        ie = eval_starts(sub, rand_init, w, val_bg, profiles[tf].ppm)
                        res = gibbs_sampling(seqs, w, iterations=iters, restarts=2, seed=s, background_probs=val_bg)
                        init_starts = rand_init
                    elif mode == "m6a":
                        ie = m5_init_eval
                        res = transformer_guided_gibbs(seqs, w, precomputed_priors=priors_by_tf[tf],
                                                       iterations=iters, restarts=2, seed=s, prior_weight=0.0, background_probs=val_bg)
                        init_starts = m5_top1
                    else:
                        ie = m5_init_eval
                        res = transformer_guided_gibbs(seqs, w, precomputed_priors=priors_by_tf[tf],
                                                       iterations=iters, restarts=2, seed=s, prior_weight=1.0, background_probs=val_bg)
                        init_starts = m5_top1

                    fin_starts = [int(p["Predicted_Start"]) for p in res["predictions"]]
                    fe = eval_starts(sub, fin_starts, w, val_bg, profiles[tf].ppm)

                    # Check how often Gibbs degraded an initially exact start!
                    degraded = float(np.mean([(ist == ts) and (fst != ts) for ist, fst, ts in zip(init_starts, fin_starts, t_starts)]))

                    init_objs.append(ie["objective"])
                    final_objs.append(float(res["Objective_Score"]))
                    init_ious.append(ie["macro_pos_iou"])
                    final_ious.append(fe["macro_pos_iou"])
                    init_exacts.append(ie["exact_start"])
                    final_exacts.append(fe["exact_start"])
                    phase_shifts.append(fe["phase_shift_1_3_rate"])
                    degraded_rates.append(degraded)
                    rts.append(float(res["Runtime"]))

                conv_rows.append({
                    "Sweeps": sweeps,
                    "Iterations": iters,
                    "Method": method_name,
                    "TF_Name": tf,
                    "N_Seeds": len(seeds_list),
                    "Init_Obj_Mean": round(float(np.mean(init_objs)), 2),
                    "Final_Obj_Mean": round(float(np.mean(final_objs)), 2),
                    "Final_Obj_Std": round(float(np.std(final_objs, ddof=1)), 2),
                    "Init_IoU_Mean": round(float(np.mean(init_ious)), 4),
                    "Final_IoU_Mean": round(float(np.mean(final_ious)), 4),
                    "Final_IoU_Std": round(float(np.std(final_ious, ddof=1)), 4),
                    "Init_Exact_Mean": round(float(np.mean(init_exacts)), 4),
                    "Final_Exact_Mean": round(float(np.mean(final_exacts)), 4),
                    "Final_Exact_Std": round(float(np.std(final_exacts, ddof=1)), 4),
                    "Phase_Shift_1_3_Mean": round(float(np.mean(phase_shifts)), 4),
                    "Degraded_From_Init_Rate": round(float(np.mean(degraded_rates)), 4),
                    "Runtime_Mean_s": round(float(np.mean(rts)), 3),
                })

    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(OUT_DIR / "convergence_summary.csv", index=False)
    print(conv_df.groupby(["Sweeps", "Method"], as_index=False)[["Final_Obj_Mean", "Final_IoU_Mean", "Final_Exact_Mean", "Phase_Shift_1_3_Mean", "Degraded_From_Init_Rate", "Runtime_Mean_s"]].mean().to_string(index=False))

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    pos_abl = abl_df[abl_df["Scope"] == "Val_Positives_360"]
    axes[0].barh(pos_abl["Method"], pos_abl["Mean_Exact_Start"], color=["#e67e22", "#3498db", "#85c1e9", "#1abc9c", "#2ecc71"])
    axes[0].set_xlim(0, 1.0); axes[0].set_title("Phase 4 Validation Ablation: Exact Start Accuracy"); axes[0].invert_yaxis()
    axes[1].barh(pos_abl["Method"], pos_abl["Mean_Base_F1"], color=["#e67e22", "#3498db", "#85c1e9", "#1abc9c", "#2ecc71"])
    axes[1].set_xlim(0, 1.0); axes[1].set_title("Phase 4 Validation Ablation: Base-Level F1"); axes[1].invert_yaxis()
    plt.tight_layout(); plt.savefig(PLOT_DIR / "audit_hybrid_ablation.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    agg_c = conv_df.groupby(["Sweeps", "Method"], as_index=False)[["Final_Exact_Mean", "Final_Exact_Std", "Final_Obj_Mean"]].mean()
    for m_name, col, mk in [("M3_Standard_Gibbs", "#e67e22", "^"), ("M6a_InitOnly_Gibbs", "#1abc9c", "s"), ("M6_Guided_Gibbs", "#2ecc71", "D")]:
        sub_c = agg_c[agg_c["Method"] == m_name].sort_values("Sweeps")
        axes[0].errorbar(sub_c["Sweeps"], sub_c["Final_Exact_Mean"], yerr=sub_c["Final_Exact_Std"], marker=mk, color=col, lw=2, capsize=3, label=m_name)
        axes[1].plot(sub_c["Sweeps"], sub_c["Final_Obj_Mean"], marker=mk, color=col, lw=2, label=m_name)
    axes[0].set_title("Phase 5: Exact Start Accuracy vs. Gibbs Sweeps (5 seeds)"); axes[0].set_xlabel("Sweeps"); axes[0].set_ylabel("Exact Start"); axes[0].set_ylim(0, 1.0); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_title("Phase 5: Mean Gibbs Objective vs. Sweeps (5 seeds)"); axes[1].set_xlabel("Sweeps"); axes[1].set_ylabel("Log2-Odds Objective"); axes[1].grid(alpha=0.3); axes[1].legend()
    plt.tight_layout(); plt.savefig(PLOT_DIR / "audit_convergence_sweeps.png", dpi=150); plt.close(fig)
    print("\nSaved Phase 4-5 CSVs and plots under results/audit/")


if __name__ == "__main__":
    main()
