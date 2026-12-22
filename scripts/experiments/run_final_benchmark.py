"""Stage 6 — Final One-Shot Held-Out Benchmark for MotifLab (M1–M6).

Evaluates all 6 methods under frozen validation-selected hyperparameters:
  - M1: K-mer Enrichment Analysis (sparse observed-only)
  - M2: JASPAR Reference PWM/PSSM Scanning (upper-bound reference baseline)
  - M3: Standard OOPS Gibbs Sampling (random initialization)
  - M4: Standard OOPS Expectation-Maximization (EM)
  - M5: Custom Transformer Encoder (M5_V10_D3_BIO, 452k params, RC-symmetric)
  - M6: Hybrid Transformer-Guided Gibbs Sampling (frozen beta=1.0, plus M6a beta=0.0 ablation)

Benchmarks:
  1. Held-out Synthetic Test Split (450 sequences: 360 positives + 90 negatives)
  2. Controlled Paired Mutation Variants (1,440 sequences: 360 test positives x 0/10/20/30%)
  3. Real Biological ENCODE K562 GRCh38 Peaks (600 sequences: 200 MAX, 200 CTCF, 200 REST)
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
    detect_motifs_pwm,
    ppm_to_pwm,
    scan_sequence_pwm,
)
from src.dna_utils import create_motif_mask
from src.evaluation import (
    compare_ppms,
    evaluate_localization,
    expected_uniform_summit_distance,
    motif_coverage,
    relative_score_threshold,
    select_threshold_by_f1,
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

OUT_DIR = PROJECT_ROOT / "results" / "final_benchmark"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TF_JASPAR = {"MAX": "MA0058.4", "CTCF": "MA0139.2", "REST": "MA0138.2"}
TFS = ["MAX", "CTCF", "REST"]


def eval_pos_group(
    df_pos: pd.DataFrame,
    pred_starts: list[int],
    motif_length: int,
    ppm: np.ndarray | None,
    ref_ppm: np.ndarray,
) -> dict[str, Any]:
    seq_len = int(df_pos["Sequence_Length"].iloc[0])
    t_starts = df_pos["Motif_Start"].astype(int).tolist()
    t_ends = df_pos["Motif_End"].astype(int).tolist()
    t_masks = np.stack([create_motif_mask(seq_len, s, e) for s, e in zip(t_starts, t_ends)])
    p_masks = np.stack([create_motif_mask(seq_len, s, s + motif_length) for s in pred_starts])
    loc = evaluate_localization(t_masks, p_masks)
    sim_r = None
    if ppm is not None:
        sim = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80)
        sim_r = sim["pearson_r"]
    exact = float(np.mean([ps == ts for ps, ts in zip(pred_starts, t_starts)]))
    all_mae = float(np.mean([abs(ps - ts) for ps, ts in zip(pred_starts, t_starts)]))
    return {
        "f1": float(loc["base_level_all"]["f1"]),
        "iou": float(loc["base_level_all"]["iou"]),
        "exact_start_acc": exact,
        "all_start_mae": all_mae,
        "matched_mae": loc["positive_localization"]["mean_abs_start_error_matched"],
        "detection_rate": float(loc["positive_localization"]["motif_detection_rate"]),
        "jaspar_r": sim_r,
    }


def calibrate_pwm_threshold_on_val(
    val_df: pd.DataFrame,
    tf: str,
    pwm: np.ndarray,
    both_strands: bool = False,
) -> float:
    """Select PWM score threshold strictly on validation (TF positives + all val negatives)."""
    sub = val_df[(val_df["Is_Positive"] == 0) | (val_df["TF_Name"] == tf)].reset_index(drop=True)
    seq_len = int(sub["Sequence_Length"].iloc[0])
    w = pwm.shape[1]
    t_masks = np.stack([
        create_motif_mask(seq_len, int(r["Motif_Start"]), int(r["Motif_End"]))
        if int(r["Is_Positive"]) == 1 else np.zeros(seq_len, dtype=np.int8)
        for _, r in sub.iterrows()
    ])
    scores = []
    starts = []
    for seq in sub["Sequence"].tolist():
        hit = scan_sequence_pwm(seq, pwm, scan_reverse_complement=both_strands)
        scores.append(float(hit["best_score"]))
        starts.append(int(hit["best_start"]))
    scores_arr = np.asarray(scores, dtype=np.float64)

    best_thr, best_f1 = float(np.median(scores_arr)), -1.0
    for thr in np.quantile(scores_arr, np.linspace(0.05, 0.95, 37)):
        p_masks = np.stack([
            create_motif_mask(seq_len, s, s + w) if sc >= thr else np.zeros(seq_len, dtype=np.int8)
            for s, sc in zip(starts, scores_arr)
        ])
        f1 = float(evaluate_localization(t_masks, p_masks)["base_level_all"]["f1"])
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def scan_mixed_test_with_pwm(
    test_df: pd.DataFrame,
    tf: str,
    pwm: np.ndarray,
    threshold: float,
    both_strands: bool = False,
    presence_gate: np.ndarray | None = None,
    tau_pres: float = 0.0,
) -> dict[str, Any]:
    sub = test_df[(test_df["Is_Positive"] == 0) | (test_df["TF_Name"] == tf)].reset_index(drop=True)
    seq_len = int(sub["Sequence_Length"].iloc[0])
    w = pwm.shape[1]
    t_masks = np.stack([
        create_motif_mask(seq_len, int(r["Motif_Start"]), int(r["Motif_End"]))
        if int(r["Is_Positive"]) == 1 else np.zeros(seq_len, dtype=np.int8)
        for _, r in sub.iterrows()
    ])
    p_masks_list = []
    for i, seq in enumerate(sub["Sequence"].tolist()):
        hit = scan_sequence_pwm(seq, pwm, scan_reverse_complement=both_strands)
        allow = float(hit["best_score"]) >= threshold
        if presence_gate is not None:
            allow = allow and (float(presence_gate[i]) >= tau_pres)
        if allow:
            s = int(hit["best_start"])
            p_masks_list.append(create_motif_mask(seq_len, s, s + w))
        else:
            p_masks_list.append(np.zeros(seq_len, dtype=np.int8))
    p_masks = np.stack(p_masks_list)
    loc = evaluate_localization(t_masks, p_masks)
    return {
        "base_f1": float(loc["base_level_all"]["f1"]),
        "base_iou": float(loc["base_level_all"]["iou"]),
        "pos_exact_start": float(loc["positive_localization"]["exact_start_accuracy"]),
        "seq_presence_f1": float(loc["sequence_level"]["f1"]),
        "neg_fp_rate": float(loc["negative_analysis"]["false_positive_sequence_rate"]),
    }


def main() -> None:
    sel = json.loads((OUT_DIR / "m6_validation_selection.json").read_text())
    m6_beta = float(sel["selected_prior_weight"])
    m6_iters = int(sel["selected_iterations"])
    m6_restarts = int(sel["selected_restarts"])
    tau_pres = float(sel["selected_presence_threshold"])
    seed = 42

    val_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_val.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_test.csv")
    mut_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "test_mutation_variants.csv")
    enc_df = pd.read_csv(PROJECT_ROOT / "data" / "encode" / "encode_dataset.csv")

    profiles = {
        tf: load_jaspar_profile(PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar")
        for tf, jid in TF_JASPAR.items()
    }
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    synth_bg = compute_background_probabilities(val_df["Sequence"].tolist())

    # =========================================================================
    # BENCHMARK 1: HELD-OUT SYNTHETIC TEST SPLIT (450 seqs = 360 pos + 90 neg)
    # =========================================================================
    print("=== BENCHMARK 1: HELD-OUT SYNTHETIC TEST SPLIT (360 pos + 90 neg) ===")
    test_pos_methods = [
        "M1_Kmer", "M2_JASPAR_PWM_Ref", "M3_Standard_Gibbs",
        "M4_EM", "M5_V10_D3_BIO", "M6a_InitOnly_Gibbs", "M6_Guided_Gibbs",
    ]
    b1_per_tf: dict[str, dict[str, Any]] = {m: {} for m in test_pos_methods}
    conv_histories: dict[str, dict[str, list[float]]] = {tf: {} for tf in TFS}
    discovered_pwms_test: dict[str, dict[str, np.ndarray]] = {m: {} for m in ["M2_JASPAR_PWM_Ref", "M3_Standard_Gibbs", "M4_EM", "M6_Guided_Gibbs"]}

    for tf in TFS:
        sub = test_df[(test_df["Is_Positive"] == 1) & (test_df["TF_Name"] == tf)].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        ref_pwm = ppm_to_pwm(ref_ppm, synth_bg)
        discovered_pwms_test["M2_JASPAR_PWM_Ref"][tf] = ref_pwm

        # M1: K-mer
        t0 = time.perf_counter()
        kres = run_kmer_analysis(seqs, k=w, sequence_ids=ids)
        rt_k = time.perf_counter() - t0
        k_starts = [int(p["Predicted_Start"]) if int(p["Predicted_Start"]) >= 0 else 0 for p in kres["predictions"]]
        m_k = eval_pos_group(sub, k_starts, w, None, ref_ppm)
        m_k["runtime"] = rt_k
        b1_per_tf["M1_Kmer"][tf] = m_k

        # M2: JASPAR Reference PWM (upper-bound reference baseline)
        t0 = time.perf_counter()
        m2_starts = [int(scan_sequence_pwm(s, ref_pwm, scan_reverse_complement=False)["best_start"]) for s in seqs]
        rt_m2 = time.perf_counter() - t0
        m_m2 = eval_pos_group(sub, m2_starts, w, ref_ppm, ref_ppm)
        m_m2["runtime"] = rt_m2
        b1_per_tf["M2_JASPAR_PWM_Ref"][tf] = m_m2

        # M3: Standard Gibbs
        g_res = gibbs_sampling(seqs, w, iterations=m6_iters, restarts=m6_restarts, seed=seed, sequence_ids=ids, background_probs=synth_bg)
        g_starts = [int(p["Predicted_Start"]) for p in g_res["predictions"]]
        m_m3 = eval_pos_group(sub, g_starts, w, g_res["PPM"], ref_ppm)
        m_m3["runtime"] = float(g_res["Runtime"])
        m_m3["objective"] = float(g_res["Objective_Score"])
        b1_per_tf["M3_Standard_Gibbs"][tf] = m_m3
        conv_histories[tf]["M3_Standard_Gibbs"] = list(g_res["Convergence_History"])
        discovered_pwms_test["M3_Standard_Gibbs"][tf] = g_res["PWM"]

        # M4: EM
        e_res = expectation_maximization(seqs, w, max_iterations=50, restarts=m6_restarts, seed=seed, sequence_ids=ids, background_probs=synth_bg)
        e_starts = [int(p["Predicted_Start"]) for p in e_res["predictions"]]
        m_m4 = eval_pos_group(sub, e_starts, w, e_res["PPM"], ref_ppm)
        m_m4["runtime"] = float(e_res["Runtime"])
        b1_per_tf["M4_EM"][tf] = m_m4
        discovered_pwms_test["M4_EM"][tf] = e_res["PWM"]

        # M5: Standalone V10_D3_BIO Transformer
        priors = extract_transformer_priors(seqs, w, model, device="cpu")
        m_m5 = eval_pos_group(sub, priors["top1_starts"], w, None, ref_ppm)
        m_m5["runtime"] = float(priors["inference_runtime"])
        b1_per_tf["M5_V10_D3_BIO"][tf] = m_m5

        # M6a: Init-Only Gibbs (beta=0.0)
        h0_res = transformer_guided_gibbs(
            seqs, w, precomputed_priors=priors, iterations=m6_iters, restarts=m6_restarts,
            seed=seed, prior_weight=0.0, sequence_ids=ids, background_probs=synth_bg,
        )
        h0_starts = [int(p["Predicted_Start"]) for p in h0_res["predictions"]]
        m_m6a = eval_pos_group(sub, h0_starts, w, h0_res["PPM"], ref_ppm)
        m_m6a["runtime"] = float(h0_res["Runtime"])
        m_m6a["objective"] = float(h0_res["Objective_Score"])
        b1_per_tf["M6a_InitOnly_Gibbs"][tf] = m_m6a
        conv_histories[tf]["M6a_InitOnly_Gibbs"] = list(h0_res["Convergence_History"])

        # M6: Frozen Guided Gibbs (beta=1.0)
        h_res = transformer_guided_gibbs(
            seqs, w, precomputed_priors=priors, iterations=m6_iters, restarts=m6_restarts,
            seed=seed, prior_weight=m6_beta, sequence_ids=ids, background_probs=synth_bg,
        )
        h_starts = [int(p["Predicted_Start"]) for p in h_res["predictions"]]
        m_m6 = eval_pos_group(sub, h_starts, w, h_res["PPM"], ref_ppm)
        m_m6["runtime"] = float(h_res["Runtime"])
        m_m6["objective"] = float(h_res["Objective_Score"])
        b1_per_tf["M6_Guided_Gibbs"][tf] = m_m6
        conv_histories[tf]["M6_Guided_Gibbs"] = list(h_res["Convergence_History"])
        discovered_pwms_test["M6_Guided_Gibbs"][tf] = h_res["PWM"]

    b1_rows = []
    for m in test_pos_methods:
        b1_rows.append({
            "Method": m,
            "Mean_F1": float(np.mean([b1_per_tf[m][tf]["f1"] for tf in TFS])),
            "Mean_IoU": float(np.mean([b1_per_tf[m][tf]["iou"] for tf in TFS])),
            "Mean_Exact_Start": float(np.mean([b1_per_tf[m][tf]["exact_start_acc"] for tf in TFS])),
            "Mean_All_MAE": float(np.mean([b1_per_tf[m][tf]["all_start_mae"] for tf in TFS])),
            "Mean_Detection_Rate": float(np.mean([b1_per_tf[m][tf]["detection_rate"] for tf in TFS])),
            "Mean_JASPAR_r": (
                float(np.mean([b1_per_tf[m][tf]["jaspar_r"] for tf in TFS]))
                if all(b1_per_tf[m][tf]["jaspar_r"] is not None for tf in TFS)
                else None
            ),
            "MAX_Exact": b1_per_tf[m]["MAX"]["exact_start_acc"],
            "CTCF_Exact": b1_per_tf[m]["CTCF"]["exact_start_acc"],
            "REST_Exact": b1_per_tf[m]["REST"]["exact_start_acc"],
            "Total_Runtime_s": float(sum(b1_per_tf[m][tf]["runtime"] for tf in TFS)),
        })
    b1_df = pd.DataFrame(b1_rows)
    b1_df.to_csv(OUT_DIR / "benchmark1_synthetic_test_positives.csv", index=False)
    print(b1_df.to_string(index=False))

    # Transductive mixed test: profiles fitted to labeled positive test groups.
    # Use run_independent_benchmark.py for inductive motif detection.
    print("\n=== BENCHMARK 1B: TRANSDUCTIVE MIXED TEST (Test-Fitted Profiles, Val-Calibrated Thresholds) ===")
    test_all_pres = extract_transformer_priors(test_df["Sequence"].tolist(), 6, model, device="cpu")["presence_probs"]
    mixed_rows = []
    for m in ["M2_JASPAR_PWM_Ref", "M3_Standard_Gibbs", "M4_EM", "M6_Guided_Gibbs", "M6_Guided_Gibbs+PresGate"]:
        tf_res = []
        base_m = "M6_Guided_Gibbs" if m == "M6_Guided_Gibbs+PresGate" else m
        use_gate = (m == "M6_Guided_Gibbs+PresGate")
        for tf in TFS:
            pwm = discovered_pwms_test[base_m][tf]
            thr = calibrate_pwm_threshold_on_val(val_df, tf, pwm, both_strands=False)
            sub_mask = ((test_df["Is_Positive"] == 0) | (test_df["TF_Name"] == tf)).to_numpy()
            gate_arr = test_all_pres[sub_mask] if use_gate else None
            tf_res.append(scan_mixed_test_with_pwm(test_df, tf, pwm, thr, both_strands=False, presence_gate=gate_arr, tau_pres=tau_pres))
        mixed_rows.append({
            "Method": m,
            "Mean_Base_F1": float(np.mean([r["base_f1"] for r in tf_res])),
            "Mean_Base_IoU": float(np.mean([r["base_iou"] for r in tf_res])),
            "Mean_Pos_Exact_Start": float(np.mean([r["pos_exact_start"] for r in tf_res])),
            "Mean_Seq_Presence_F1": float(np.mean([r["seq_presence_f1"] for r in tf_res])),
            "Mean_Neg_FP_Rate": float(np.mean([r["neg_fp_rate"] for r in tf_res])),
        })
    mixed_df = pd.DataFrame(mixed_rows)
    mixed_df.to_csv(OUT_DIR / "benchmark1b_synthetic_test_mixed.csv", index=False)
    print(mixed_df.to_string(index=False))

    # =========================================================================
    # BENCHMARK 2: CONTROLLED MUTATION ROBUSTNESS (1,440 seqs: 0/10/20/30%)
    # =========================================================================
    print("\n=== BENCHMARK 2: CONTROLLED MUTATION ROBUSTNESS (1,440 test variants) ===")
    mut_rates = sorted(mut_df["Mutation_Rate"].unique().tolist())
    mut_rows = []
    for mr in mut_rates:
        for tf in TFS:
            sub = mut_df[(mut_df["Mutation_Rate"] == mr) & (mut_df["TF_Name"] == tf)].reset_index(drop=True)
            seqs = sub["Sequence"].tolist()
            ids = sub["Sequence_ID"].tolist()
            ref_ppm = profiles[tf].ppm
            w = int(ref_ppm.shape[1])
            ref_pwm = ppm_to_pwm(ref_ppm, synth_bg)

            # M2 Reference PWM
            m2_s = [int(scan_sequence_pwm(s, ref_pwm, scan_reverse_complement=False)["best_start"]) for s in seqs]
            # M3 Standard Gibbs
            g_r = gibbs_sampling(seqs, w, iterations=m6_iters, restarts=m6_restarts, seed=seed, sequence_ids=ids, background_probs=synth_bg)
            m3_s = [int(p["Predicted_Start"]) for p in g_r["predictions"]]
            # M4 EM
            e_r = expectation_maximization(seqs, w, max_iterations=50, restarts=m6_restarts, seed=seed, sequence_ids=ids, background_probs=synth_bg)
            m4_s = [int(p["Predicted_Start"]) for p in e_r["predictions"]]
            # M5 V10_D3_BIO
            pri = extract_transformer_priors(seqs, w, model, device="cpu")
            m5_s = list(pri["top1_starts"])
            # M6 Guided Gibbs
            h_r = transformer_guided_gibbs(
                seqs, w, precomputed_priors=pri, iterations=m6_iters, restarts=m6_restarts,
                seed=seed, prior_weight=m6_beta, sequence_ids=ids, background_probs=synth_bg,
            )
            m6_s = [int(p["Predicted_Start"]) for p in h_r["predictions"]]

            for m_name, starts, ppm in [
                ("M2_JASPAR_PWM_Ref", m2_s, ref_ppm),
                ("M3_Standard_Gibbs", m3_s, g_r["PPM"]),
                ("M4_EM", m4_s, e_r["PPM"]),
                ("M5_V10_D3_BIO", m5_s, None),
                ("M6_Guided_Gibbs", m6_s, h_r["PPM"]),
            ]:
                ev = eval_pos_group(sub, starts, w, ppm, ref_ppm)
                mut_rows.append({
                    "Mutation_Rate": float(mr), "TF_Name": tf, "Method": m_name,
                    "F1": ev["f1"], "Exact_Start": ev["exact_start_acc"],
                    "All_MAE": ev["all_start_mae"], "JASPAR_r": ev["jaspar_r"],
                })
    mut_res_df = pd.DataFrame(mut_rows)
    mut_res_df.to_csv(OUT_DIR / "benchmark2_mutation_robustness_per_tf.csv", index=False)
    mut_agg = mut_res_df.groupby(["Mutation_Rate", "Method"], as_index=False)[["F1", "Exact_Start", "All_MAE", "JASPAR_r"]].mean()
    mut_agg.to_csv(OUT_DIR / "benchmark2_mutation_robustness_summary.csv", index=False)
    print(mut_agg.pivot(index="Mutation_Rate", columns="Method", values="Exact_Start").to_string())

    # =========================================================================
    # BENCHMARK 3: REAL BIOLOGICAL ENCODE K562 GRCh38 (600 sequences)
    # =========================================================================
    print("\n=== BENCHMARK 3: REAL BIOLOGICAL ENCODE K562 GRCh38 (600 sequences, label-free) ===")
    enc_bg = compute_background_probabilities(enc_df["Sequence"].tolist())
    rng_shuf = np.random.default_rng(42)
    enc_rows = []

    for tf in TFS:
        sub = enc_df[enc_df["TF_Name"] == tf].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        ref_pwm = ppm_to_pwm(ref_ppm, enc_bg)
        summit_off = np.full(len(seqs), 64.0, dtype=np.float64)
        unif_dist = expected_uniform_summit_distance(128, w, 64.0)

        # Shuffled negative controls (same nucleotide composition per sequence)
        shuf_seqs = []
        for s in seqs:
            arr = list(s)
            rng_shuf.shuffle(arr)
            shuf_seqs.append("".join(arr))

        # M1: K-mer
        t0 = time.perf_counter()
        k_res = run_kmer_analysis(seqs, k=w, sequence_ids=ids)
        rt_k = time.perf_counter() - t0
        k_starts = [int(p["Predicted_Start"]) if int(p["Predicted_Start"]) >= 0 else 0 for p in k_res["predictions"]]

        # M2: JASPAR Reference PWM (both strands)
        t0 = time.perf_counter()
        m2_hits = [scan_sequence_pwm(s, ref_pwm, scan_reverse_complement=True) for s in seqs]
        rt_m2 = time.perf_counter() - t0
        m2_starts = [int(h["best_start"]) for h in m2_hits]

        # M3: Standard Gibbs (both strands, 800 iters for 200 seqs = 4 sweeps)
        g_res = gibbs_sampling(seqs, w, iterations=800, restarts=m6_restarts, seed=seed, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        m3_starts = [int(p["Predicted_Start"]) for p in g_res["predictions"]]

        # M4: EM (both strands)
        e_res = expectation_maximization(seqs, w, max_iterations=50, restarts=m6_restarts, seed=seed, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        m4_starts = [int(p["Predicted_Start"]) for p in e_res["predictions"]]

        # M5: V10_D3_BIO Direct Prior
        pri = extract_transformer_priors(seqs, w, model, device="cpu")
        m5_starts = list(pri["top1_starts"])

        # M6: Guided Gibbs (both strands, frozen beta=1.0)
        h_res = transformer_guided_gibbs(
            seqs, w, precomputed_priors=pri, iterations=800, restarts=m6_restarts,
            seed=seed, prior_weight=m6_beta, sequence_ids=ids, background_probs=enc_bg, both_strands=True,
        )
        m6_starts = [int(p["Predicted_Start"]) for p in h_res["predictions"]]

        for m_name, starts, ppm, pwm, cons, rt in [
            ("M1_Kmer", k_starts, None, None, k_res["Consensus_Motif"], rt_k),
            ("M2_JASPAR_PWM_Ref", m2_starts, ref_ppm, ref_pwm, ppm_to_consensus(ref_ppm), rt_m2),
            ("M3_Standard_Gibbs", m3_starts, g_res["PPM"], g_res["PWM"], g_res["Consensus_Motif"], float(g_res["Runtime"])),
            ("M4_EM", m4_starts, e_res["PPM"], e_res["PWM"], e_res["Consensus_Motif"], float(e_res["Runtime"])),
            ("M5_V10_D3_BIO", m5_starts, None, None, "N/A (per-seq)", float(pri["inference_runtime"])),
            ("M6_Guided_Gibbs", m6_starts, h_res["PPM"], h_res["PWM"], h_res["Consensus_Motif"], float(h_res["Runtime"])),
        ]:
            ends = [s + w for s in starts]
            sdists = summit_distances(starts, ends, summit_off)
            ssum = summarize_summit_distances(sdists, within=(10, 20))
            sim_r = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80)["pearson_r"] if ppm is not None else None

            cov_real, cov_shuf = None, None
            if pwm is not None:
                thr_rel = relative_score_threshold(pwm, relative=0.75)
                real_sc = [float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in seqs]
                shuf_sc = [float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in shuf_seqs]
                cov_real = float(motif_coverage(real_sc, thr_rel))
                cov_shuf = float(motif_coverage(shuf_sc, thr_rel))

            enc_rows.append({
                "TF_Name": tf, "Method": m_name, "Consensus": cons,
                "JASPAR_r": sim_r,
                "Median_Summit_Dist_bp": float(ssum["median"]),
                "Uniform_Random_Dist_bp": float(unif_dist),
                "Within_20bp_Rate": float(ssum["within_20bp_rate"]),
                "Real_Coverage_75pct": cov_real,
                "Shuffled_Coverage_75pct": cov_shuf,
                "Runtime_s": rt,
            })

    enc_res_df = pd.DataFrame(enc_rows)
    enc_res_df.to_csv(OUT_DIR / "benchmark3_encode_biological.csv", index=False)
    print(enc_res_df.to_string(index=False))

    # =========================================================================
    # PLOTS
    # =========================================================================
    # 1. Synthetic test bar chart
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=150)
    colors = ["#95a5a6", "#34495e", "#e67e22", "#9b59b6", "#3498db", "#1abc9c", "#2ecc71"]
    for ax, col, title in [
        (axes[0], "Mean_F1", "Held-Out Test: Base-Level F1"),
        (axes[1], "Mean_Exact_Start", "Held-Out Test: Exact Start Accuracy"),
        (axes[2], "Mean_JASPAR_r", "Held-Out Test: JASPAR PPM Pearson r"),
    ]:
        sub_p = b1_df.dropna(subset=[col])
        ax.barh(sub_p["Method"], sub_p[col], color=colors[:len(sub_p)])
        ax.set_xlim(0, 1.05)
        ax.set_title(title)
        ax.invert_yaxis()
        for idx_r, val in enumerate(sub_p[col]):
            ax.text(val + 0.01, idx_r, f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "synthetic_test_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Controlled mutation robustness curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    style = {
        "M2_JASPAR_PWM_Ref": ("--", "s", "#34495e"),
        "M3_Standard_Gibbs": ("-", "^", "#e67e22"),
        "M4_EM": ("-", "v", "#9b59b6"),
        "M5_V10_D3_BIO": ("-", "o", "#3498db"),
        "M6_Guided_Gibbs": ("-", "D", "#2ecc71"),
    }
    for m_name, (ls, mk, col) in style.items():
        sub_m = mut_agg[mut_agg["Method"] == m_name].sort_values("Mutation_Rate")
        axes[0].plot(sub_m["Mutation_Rate"] * 100, sub_m["Exact_Start"], ls=ls, marker=mk, color=col, lw=2, label=m_name)
        axes[1].plot(sub_m["Mutation_Rate"] * 100, sub_m["F1"], ls=ls, marker=mk, color=col, lw=2, label=m_name)
    axes[0].set_title("Mutation Robustness: Exact Start Accuracy")
    axes[0].set_xlabel("Mutation Rate (%)"); axes[0].set_ylabel("Exact Start Accuracy"); axes[0].set_ylim(0, 1.05); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].set_title("Mutation Robustness: Base-Level F1")
    axes[1].set_xlabel("Mutation Rate (%)"); axes[1].set_ylabel("Base F1"); axes[1].set_ylim(0, 1.05); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "mutation_robustness_curves.png", dpi=150)
    plt.close(fig)

    # 3. Gibbs convergence curves (M3 vs M6a vs M6)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for ax, tf in zip(axes, TFS):
        for m_name, col in [("M3_Standard_Gibbs", "#e67e22"), ("M6a_InitOnly_Gibbs", "#1abc9c"), ("M6_Guided_Gibbs", "#2ecc71")]:
            hist = conv_histories[tf][m_name]
            ax.plot(range(len(hist)), hist, label=m_name, color=col, lw=1.8)
        ax.set_title(f"{tf}: Gibbs Objective Convergence")
        ax.set_xlabel("Iteration (single-sequence update)")
        ax.set_ylabel("Log2-Odds Objective")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "gibbs_convergence_m3_vs_m6.png", dpi=150)
    plt.close(fig)

    # 4. Real ENCODE biological comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    enc_piv_r = enc_res_df.dropna(subset=["JASPAR_r"]).pivot(index="TF_Name", columns="Method", values="JASPAR_r").reindex(TFS)
    enc_piv_r.plot(kind="bar", ax=axes[0], rot=0)
    axes[0].set_title("Real ENCODE (600 peaks): JASPAR PPM Similarity (r)")
    axes[0].set_ylabel("Pearson r"); axes[0].set_ylim(0, 1.08); axes[0].grid(axis="y", alpha=0.3)

    enc_piv_d = enc_res_df.pivot(index="TF_Name", columns="Method", values="Median_Summit_Dist_bp").reindex(TFS)
    enc_piv_d.plot(kind="bar", ax=axes[1], rot=0)
    axes[1].axhline(30.0, color="red", ls="--", lw=1.0, label="Approx. Uniform Random (~30 bp)")
    axes[1].set_title("Real ENCODE (600 peaks): Median Summit Distance (Lower = Closer)")
    axes[1].set_ylabel("Distance from Peak Summit (bp)"); axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "encode_biological_comparison.png", dpi=150)
    plt.close(fig)

    # Save complete master JSON
    master = {
        "frozen_m6_config": sel,
        "benchmark1_test_positives": b1_rows,
        "benchmark1b_test_mixed": mixed_rows,
        "benchmark2_mutation_summary": mut_agg.to_dict(orient="records"),
        "benchmark3_encode_biological": enc_rows,
    }
    (OUT_DIR / "final_benchmark_summary.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved all final benchmark tables, JSON, and 4 plots to {OUT_DIR}")


if __name__ == "__main__":
    main()
