"""Validation-only hyperparameter selection & ablation for M6 Transformer-Guided Gibbs Sampling.

Strictly uses ``data/synthetic/synthetic_dataset_val.csv`` ONLY (zero test-split access!).
Compares M3 (Standard Random Gibbs), M5 (Standalone V10_D3_BIO), M6a (Init-Only, beta=0),
and M6b (Bayesian Prior-Guided Gibbs, beta in {0.25, 0.5, 1.0, 2.0}) across MAX, CTCF, REST,
and freezes the winning M6 configuration for the final held-out test & ENCODE benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.classical.gibbs import gibbs_sampling
from src.dna_utils import create_motif_mask
from src.evaluation import (
    compare_ppms,
    evaluate_localization,
)
from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)
from src.jaspar_loader import load_jaspar_profile

TF_JASPAR = {"MAX": "MA0058.4", "CTCF": "MA0139.2", "REST": "MA0138.2"}
from src.models.transformer import load_transformer_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "results" / "final_benchmark"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_group_predictions(
    df_pos: pd.DataFrame,
    pred_starts: list[int],
    motif_length: int,
    ppm: np.ndarray | None,
    ref_ppm: np.ndarray,
) -> dict[str, Any]:
    seq_len = int(df_pos["Sequence_Length"].iloc[0])
    true_starts = df_pos["Motif_Start"].astype(int).tolist()
    true_ends = df_pos["Motif_End"].astype(int).tolist()

    true_masks = np.stack([create_motif_mask(seq_len, s, e) for s, e in zip(true_starts, true_ends)])
    pred_masks = np.stack([create_motif_mask(seq_len, s, s + motif_length) for s in pred_starts])

    loc = evaluate_localization(true_masks, pred_masks)

    sim_r = None
    if ppm is not None:
        sim = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80)
        sim_r = sim["pearson_r"]

    exact = float(np.mean([ps == ts for ps, ts in zip(pred_starts, true_starts)]))
    all_mae = float(np.mean([abs(ps - ts) for ps, ts in zip(pred_starts, true_starts)]))

    return {
        "f1": float(loc["base_level_all"]["f1"]),
        "iou": float(loc["base_level_all"]["iou"]),
        "exact_start_acc": exact,
        "all_start_mae": all_mae,
        "matched_mae": loc["positive_localization"]["mean_abs_start_error_matched"],
        "detection_rate": float(loc["positive_localization"]["motif_detection_rate"]),
        "jaspar_pearson_r": sim_r,
    }


def main() -> None:
    val_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_val.csv")
    profiles = {
        tf: load_jaspar_profile(PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar")
        for tf, jid in TF_JASPAR.items()
    }
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")

    tfs = ["MAX", "CTCF", "REST"]
    iterations = 600
    restarts = 3
    seed = 42

    # Precompute Transformer priors once per TF group on validation
    priors_by_tf: dict[str, dict[str, Any]] = {}
    pos_dfs: dict[str, pd.DataFrame] = {}
    for tf in tfs:
        sub = val_df[(val_df["Is_Positive"] == 1) & (val_df["TF_Name"] == tf)].reset_index(drop=True)
        pos_dfs[tf] = sub
        w = int(profiles[tf].ppm.shape[1])
        priors_by_tf[tf] = extract_transformer_priors(sub["Sequence"].tolist(), w, model, device="cpu")

    # Calibrate presence threshold on full validation set (360 pos + 90 neg)
    all_priors = extract_transformer_priors(val_df["Sequence"].tolist(), 6, model, device="cpu")
    pres_probs = all_priors["presence_probs"]
    is_pos = val_df["Is_Positive"].astype(int).to_numpy()
    best_tau_pres, best_pres_f1 = 0.5, -1.0
    for tau in np.linspace(0.1, 0.9, 81):
        pred_pos = (pres_probs >= tau).astype(int)
        tp = int(np.sum((pred_pos == 1) & (is_pos == 1)))
        fp = int(np.sum((pred_pos == 1) & (is_pos == 0)))
        fn = int(np.sum((pred_pos == 0) & (is_pos == 1)))
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_pres_f1:
            best_pres_f1 = f1
            best_tau_pres = float(tau)
    print(f"Calibrated validation presence threshold: tau_pres={best_tau_pres:.2f} (Presence F1={best_pres_f1:.4f})\n")

    candidates = [
        ("M3_Standard_Gibbs", None),
        ("M5_V10_DirectPrior", "direct"),
        ("M6a_InitOnly_beta0.0", 0.0),
        ("M6b_Guided_beta0.25", 0.25),
        ("M6b_Guided_beta0.50", 0.50),
        ("M6b_Guided_beta1.00", 1.00),
        ("M6b_Guided_beta2.00", 2.00),
    ]

    summary_rows: list[dict[str, Any]] = []
    for name, mode in candidates:
        per_tf: dict[str, dict[str, Any]] = {}
        for tf in tfs:
            sub = pos_dfs[tf]
            seqs = sub["Sequence"].tolist()
            ids = sub["Sequence_ID"].tolist()
            w = int(profiles[tf].ppm.shape[1])
            ref_ppm = profiles[tf].ppm

            if mode is None:
                res = gibbs_sampling(seqs, w, iterations=iterations, restarts=restarts, seed=seed, sequence_ids=ids)
                starts = [int(p["Predicted_Start"]) for p in res["predictions"]]
                ppm = res["PPM"]
                obj = float(res["Objective_Score"])
                rt = float(res["Runtime"])
            elif mode == "direct":
                starts = list(priors_by_tf[tf]["top1_starts"])
                ppm = None
                obj = 0.0
                rt = float(priors_by_tf[tf]["inference_runtime"])
            else:
                res = transformer_guided_gibbs(
                    seqs, w, precomputed_priors=priors_by_tf[tf],
                    iterations=iterations, restarts=restarts, seed=seed,
                    prior_weight=float(mode), sequence_ids=ids,
                )
                starts = [int(p["Predicted_Start"]) for p in res["predictions"]]
                ppm = res["PPM"]
                obj = float(res["Objective_Score"])
                rt = float(res["Runtime"])

            m = evaluate_group_predictions(sub, starts, w, ppm, ref_ppm)
            m["objective"] = obj
            m["runtime"] = rt
            per_tf[tf] = m

        row = {
            "Method": name,
            "Prior_Weight": mode if isinstance(mode, float) else None,
            "Mean_F1": float(np.mean([per_tf[tf]["f1"] for tf in tfs])),
            "Mean_IoU": float(np.mean([per_tf[tf]["iou"] for tf in tfs])),
            "Mean_Exact_Start": float(np.mean([per_tf[tf]["exact_start_acc"] for tf in tfs])),
            "Mean_All_MAE": float(np.mean([per_tf[tf]["all_start_mae"] for tf in tfs])),
            "Mean_Detection_Rate": float(np.mean([per_tf[tf]["detection_rate"] for tf in tfs])),
            "Mean_JASPAR_r": (
                float(np.mean([per_tf[tf]["jaspar_pearson_r"] for tf in tfs]))
                if all(per_tf[tf]["jaspar_pearson_r"] is not None for tf in tfs)
                else None
            ),
            "MAX_Exact": per_tf["MAX"]["exact_start_acc"],
            "CTCF_Exact": per_tf["CTCF"]["exact_start_acc"],
            "REST_Exact": per_tf["REST"]["exact_start_acc"],
            "Total_Runtime_s": float(sum(per_tf[tf]["runtime"] for tf in tfs)),
        }
        summary_rows.append(row)

    df_out = pd.DataFrame(summary_rows)
    print("=== M6 VALIDATION ABLATION (Positive Groups: MAX=120, CTCF=120, REST=120) ===")
    print(df_out.to_string(index=False))

    # Pick winning M6 prior_weight by Mean_Exact_Start, then Mean_F1, then Mean_JASPAR_r
    m6_rows = [r for r in summary_rows if r["Prior_Weight"] is not None]
    best_m6 = max(m6_rows, key=lambda r: (r["Mean_Exact_Start"], r["Mean_F1"], r["Mean_JASPAR_r"] or 0.0))

    selection = {
        "selected_m6_method": best_m6["Method"],
        "selected_prior_weight": best_m6["Prior_Weight"],
        "selected_iterations": iterations,
        "selected_restarts": restarts,
        "selected_presence_threshold": round(best_tau_pres, 4),
        "val_presence_f1": round(best_pres_f1, 4),
        "checkpoint": str(DEFAULT_M6_CHECKPOINT.relative_to(PROJECT_ROOT)),
        "ablation_table": summary_rows,
    }
    (OUT_DIR / "m6_validation_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    df_out.to_csv(OUT_DIR / "m6_validation_ablation.csv", index=False)
    print(f"\nFrozen M6 config -> {best_m6['Method']} (prior_weight={best_m6['Prior_Weight']}, tau_pres={best_tau_pres:.2f})")


if __name__ == "__main__":
    main()
