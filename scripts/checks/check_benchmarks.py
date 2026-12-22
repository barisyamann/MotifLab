"""Phases 6, 7 & 8 — Statistical Evaluation, Runtime/Robustness Breakdowns, and ENCODE Audit.

Uses frozen validation-selected hyperparameters (zero tuning on held-out test!).
Saves:
    - results/audit/per_tf_comparison.csv
    - results/audit/statistical_analysis.json
    - results/audit/runtime_comparison.csv
    - results/audit/encode_audit_detailed.csv
    - results/audit/plots/audit_gc_robustness.png
    - results/audit/plots/audit_runtime_breakdown.png
"""

from __future__ import annotations

import json
import math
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
from src.dna_utils import create_motif_mask
from src.evaluation import (
    compare_ppms,
    evaluate_localization,
    expected_uniform_summit_distance,
    motif_coverage,
    relative_score_threshold,
    sequence_iou,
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

OUT_DIR = PROJECT_ROOT / "results" / "audit"
PLOT_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)

TF_JASPAR = {"MAX": "MA0058.4", "CTCF": "MA0139.2", "REST": "MA0138.2"}
TFS = ["MAX", "CTCF", "REST"]


def exact_mcnemar_test(a_correct: np.ndarray, b_correct: np.ndarray) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test on paired binary correctness arrays."""
    a = np.asarray(a_correct, dtype=bool)
    b = np.asarray(b_correct, dtype=bool)
    n10 = int(np.sum(a & ~b))  # A right, B wrong
    n01 = int(np.sum(~a & b))  # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial tail sum_{i=0..k} C(n, i) * 0.5^n * 2
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = min(1.0, 2.0 * tail)
    p1 = float(a.mean())
    p2 = float(b.mean())
    cohen_h = 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))
    return {
        "n_pairs": int(len(a)),
        "a_rate": round(p1, 4),
        "b_rate": round(p2, 4),
        "diff": round(p1 - p2, 4),
        "n_a_only": n10,
        "n_b_only": n01,
        "exact_mcnemar_p": float(p_val),
        "cohen_h": round(float(cohen_h), 4),
    }


def paired_bootstrap_ci(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    dz = float(diff.mean() / sd) if sd > 1e-12 else 0.0
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "cohen_dz": round(dz, 4),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def dinuc_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Simple Altschul-Erickson-style Eulerian dinucleotide-preserving shuffle."""
    s = seq.upper()
    if len(s) <= 2:
        return s
    # Fallback-safe: build outgoing edge lists per nucleotide, shuffle, trace Euler path
    # For guaranteed termination on any sequence, retry up to 20 times then fall back to mono-shuffle
    for _ in range(20):
        edges: dict[str, list[str]] = {b: [] for b in "ACGTN"}
        for i in range(len(s) - 1):
            edges[s[i]].append(s[i + 1])
        for b in edges:
            rng.shuffle(edges[b])
        # Hierholzer's algorithm from s[0]
        stack = [s[0]]
        path: list[str] = []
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
    val_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_val.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic" / "synthetic_dataset_test.csv")
    val_bio_df = pd.read_csv(PROJECT_ROOT / "data" / "synthetic_scaled" / "val_bio_challenging.csv")
    enc_df = pd.read_csv(PROJECT_ROOT / "data" / "encode" / "encode_dataset.csv")

    profiles = {
        tf: load_jaspar_profile(PROJECT_ROOT / "data" / "jaspar" / f"{jid}.jaspar")
        for tf, jid in TF_JASPAR.items()
    }
    synth_bg = compute_background_probabilities(val_df["Sequence"].tolist())

    # Measure checkpoint load time explicitly (Phase 7)
    t_load0 = time.perf_counter()
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    ckpt_load_s = time.perf_counter() - t_load0
    v10_params = int(sum(p.numel() for p in model.parameters()))
    v10_cfg = json.loads((PROJECT_ROOT / "results" / "transformer_v6_v10" / "M5_V10_D3_BIO" / "training_config.json").read_text())
    v10_train_s = float(v10_cfg.get("total_training_duration_s", 0.0))

    # =========================================================================
    # PHASE 6 & 7: PER-TF METRICS, PAIRED STATS, RUNTIME & GC BREAKDOWN
    # =========================================================================
    per_tf_rows: list[dict[str, Any]] = []
    # Store per-sequence arrays across all 360 test positives for paired stats!
    methods = ["M1_Kmer", "M2_JASPAR_PWM_Ref", "M3_Standard_Gibbs", "M4_EM", "M5_V10_D3_BIO", "M6a_InitOnly_Gibbs", "M6_Guided_Gibbs"]
    seq_exact: dict[str, list[int]] = {m: [] for m in methods}
    seq_iou: dict[str, list[float]] = {m: [] for m in methods}
    seq_gc: list[float] = []
    seq_tf: list[str] = []

    runtime_accum: dict[str, dict[str, float]] = {
        m: {"profile_or_gibbs_s": 0.0, "infer_s": 0.0, "total_s": 0.0} for m in methods
    }

    for tf in TFS:
        sub = test_df[(test_df["Is_Positive"] == 1) & (test_df["TF_Name"] == tf)].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        ref_pwm = ppm_to_pwm(ref_ppm, synth_bg)
        t_starts = sub["Motif_Start"].astype(int).tolist()
        t_ends = sub["Motif_End"].astype(int).tolist()
        t_masks = np.stack([create_motif_mask(128, s, e) for s, e in zip(t_starts, t_ends)])
        seq_gc.extend([(s.count("G") + s.count("C")) / len(s) for s in seqs])
        seq_tf.extend([tf] * len(seqs))

        # Run all 7 methods on identical test group
        t0 = time.perf_counter()
        k_res = run_kmer_analysis(seqs, k=w, sequence_ids=ids)
        rt_k = time.perf_counter() - t0
        k_starts = [int(p["Predicted_Start"]) if int(p["Predicted_Start"]) >= 0 else 0 for p in k_res["predictions"]]
        runtime_accum["M1_Kmer"]["profile_or_gibbs_s"] += rt_k
        runtime_accum["M1_Kmer"]["total_s"] += rt_k

        t0 = time.perf_counter()
        m2_starts = [int(scan_sequence_pwm(s, ref_pwm, scan_reverse_complement=False)["best_start"]) for s in seqs]
        rt_m2 = time.perf_counter() - t0
        runtime_accum["M2_JASPAR_PWM_Ref"]["profile_or_gibbs_s"] += rt_m2
        runtime_accum["M2_JASPAR_PWM_Ref"]["total_s"] += rt_m2

        g_res = gibbs_sampling(seqs, w, iterations=600, restarts=3, seed=42, sequence_ids=ids, background_probs=synth_bg)
        m3_starts = [int(p["Predicted_Start"]) for p in g_res["predictions"]]
        runtime_accum["M3_Standard_Gibbs"]["profile_or_gibbs_s"] += float(g_res["Runtime"])
        runtime_accum["M3_Standard_Gibbs"]["total_s"] += float(g_res["Runtime"])

        e_res = expectation_maximization(seqs, w, max_iterations=50, restarts=3, seed=42, sequence_ids=ids, background_probs=synth_bg)
        m4_starts = [int(p["Predicted_Start"]) for p in e_res["predictions"]]
        runtime_accum["M4_EM"]["profile_or_gibbs_s"] += float(e_res["Runtime"])
        runtime_accum["M4_EM"]["total_s"] += float(e_res["Runtime"])

        pri = extract_transformer_priors(seqs, w, model, device="cpu")
        m5_starts = list(pri["top1_starts"])
        runtime_accum["M5_V10_D3_BIO"]["infer_s"] += float(pri["inference_runtime"])
        runtime_accum["M5_V10_D3_BIO"]["total_s"] += float(pri["inference_runtime"])

        h0_res = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=600, restarts=3, seed=42, prior_weight=0.0, sequence_ids=ids, background_probs=synth_bg)
        m6a_starts = [int(p["Predicted_Start"]) for p in h0_res["predictions"]]
        runtime_accum["M6a_InitOnly_Gibbs"]["infer_s"] += float(h0_res["Transformer_Inference_Runtime"])
        runtime_accum["M6a_InitOnly_Gibbs"]["profile_or_gibbs_s"] += float(h0_res["Gibbs_Runtime"])
        runtime_accum["M6a_InitOnly_Gibbs"]["total_s"] += float(h0_res["Runtime"])

        h_res = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=600, restarts=3, seed=42, prior_weight=1.0, sequence_ids=ids, background_probs=synth_bg)
        m6_starts = [int(p["Predicted_Start"]) for p in h_res["predictions"]]
        runtime_accum["M6_Guided_Gibbs"]["infer_s"] += float(h_res["Transformer_Inference_Runtime"])
        runtime_accum["M6_Guided_Gibbs"]["profile_or_gibbs_s"] += float(h_res["Gibbs_Runtime"])
        runtime_accum["M6_Guided_Gibbs"]["total_s"] += float(h_res["Runtime"])

        for m_name, starts, ppm in [
            ("M1_Kmer", k_starts, None),
            ("M2_JASPAR_PWM_Ref", m2_starts, ref_ppm),
            ("M3_Standard_Gibbs", m3_starts, g_res["PPM"]),
            ("M4_EM", m4_starts, e_res["PPM"]),
            ("M5_V10_D3_BIO", m5_starts, None),
            ("M6a_InitOnly_Gibbs", m6a_starts, h0_res["PPM"]),
            ("M6_Guided_Gibbs", m6_starts, h_res["PPM"]),
        ]:
            p_masks = np.stack([create_motif_mask(128, s, s + w) for s in starts])
            loc = evaluate_localization(t_masks, p_masks)
            ious = [float(sequence_iou(tm, pm)) for tm, pm in zip(t_masks, p_masks)]
            # Macro sequence-level F1 (each positive seq has F1 = 2*IoU / (1 + IoU))
            macro_seq_f1 = float(np.mean([2.0 * u / (1.0 + u) if u > 0 else 0.0 for u in ious]))
            exacts = [1 if ps == ts else 0 for ps, ts in zip(starts, t_starts)]
            seq_exact[m_name].extend(exacts)
            seq_iou[m_name].extend(ious)

            sim = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80) if ppm is not None else None
            per_tf_rows.append({
                "TF_Name": tf,
                "Motif_Length": w,
                "Method": m_name,
                "Micro_Base_F1": round(float(loc["base_level_all"]["f1"]), 4),
                "Macro_Seq_F1": round(macro_seq_f1, 4),
                "Macro_Pos_IoU": round(float(np.mean(ious)), 4),
                "Exact_Start_Acc": round(float(np.mean(exacts)), 4),
                "All_MAE_bp": round(float(np.mean([abs(ps - ts) for ps, ts in zip(starts, t_starts)])), 3),
                "Matched_MAE_bp": round(float(loc["positive_localization"]["mean_abs_start_error_matched"]), 3) if loc["positive_localization"]["mean_abs_start_error_matched"] is not None else None,
                "Detection_Rate": round(float(loc["positive_localization"]["motif_detection_rate"]), 4),
                "JASPAR_r": round(float(sim["pearson_r"]), 4) if (sim and sim["pearson_r"] is not None) else None,
                "JASPAR_Shift": int(sim["best_shift"]) if (sim and sim["best_shift"] is not None) else None,
            })

    per_tf_df = pd.DataFrame(per_tf_rows)
    per_tf_df.to_csv(OUT_DIR / "per_tf_comparison.csv", index=False)

    # Paired statistical tests on 360 test positives (with Holm-Bonferroni correction)
    comparisons = [
        ("M6_vs_M3", "M6_Guided_Gibbs", "M3_Standard_Gibbs"),
        ("M6_vs_M5", "M6_Guided_Gibbs", "M5_V10_D3_BIO"),
        ("M6_vs_M4", "M6_Guided_Gibbs", "M4_EM"),
        ("M6_vs_M2_Ref", "M6_Guided_Gibbs", "M2_JASPAR_PWM_Ref"),
        ("M6_vs_M6a", "M6_Guided_Gibbs", "M6a_InitOnly_Gibbs"),
    ]
    paired_stats: dict[str, Any] = {}
    raw_pvals: list[float] = []
    comp_keys: list[str] = []
    for key, ma, mb in comparisons:
        mc = exact_mcnemar_test(np.array(seq_exact[ma]), np.array(seq_exact[mb]))
        bt_exact = paired_bootstrap_ci(np.array(seq_exact[ma]), np.array(seq_exact[mb]))
        bt_iou = paired_bootstrap_ci(np.array(seq_iou[ma]), np.array(seq_iou[mb]))
        paired_stats[key] = {
            "exact_start_mcnemar": mc,
            "exact_start_bootstrap_95ci": bt_exact,
            "seq_iou_bootstrap_95ci": bt_iou,
        }
        raw_pvals.append(mc["exact_mcnemar_p"])
        comp_keys.append(key)

    adj_pvals = holm_bonferroni(raw_pvals)
    for k, ap in zip(comp_keys, adj_pvals):
        paired_stats[k]["exact_start_mcnemar"]["holm_bonferroni_p"] = ap
        paired_stats[k]["exact_start_mcnemar"]["significant_at_0_05"] = bool(ap < 0.05)

    # GC-bin robustness breakdown on test positives
    gc_arr = np.array(seq_gc)
    gc_bins = [("<0.45", gc_arr < 0.45), ("0.45-0.55", (gc_arr >= 0.45) & (gc_arr <= 0.55)), (">0.55", gc_arr > 0.55)]
    gc_breakdown: list[dict[str, Any]] = []
    for bname, mask in gc_bins:
        if not np.any(mask):
            continue
        for m_name in ["M2_JASPAR_PWM_Ref", "M3_Standard_Gibbs", "M4_EM", "M5_V10_D3_BIO", "M6_Guided_Gibbs"]:
            gc_breakdown.append({
                "GC_Bin": bname, "N": int(mask.sum()), "Method": m_name,
                "Exact_Start": round(float(np.array(seq_exact[m_name])[mask].mean()), 4),
                "Macro_Pos_IoU": round(float(np.array(seq_iou[m_name])[mask].mean()), 4),
            })

    # Negative-category breakdown on val_bio_challenging (90 hard/easy negatives)
    neg_bio = val_bio_df[val_bio_df["Is_Positive"] == 0].reset_index(drop=True)
    neg_pres = extract_transformer_priors(neg_bio["Sequence"].tolist(), 6, model, device="cpu")["presence_probs"]
    neg_cat_breakdown = {}
    if "Negative_Category" in neg_bio.columns:
        for cat, grp in neg_bio.groupby("Negative_Category"):
            p_sub = neg_pres[grp.index.to_numpy()]
            neg_cat_breakdown[str(cat)] = {
                "n": int(len(grp)),
                "mean_presence_prob": round(float(p_sub.mean()), 4),
                "fp_rate_at_tau_0_50": round(float((p_sub >= 0.50).mean()), 4),
                "fp_rate_at_tau_0_10": round(float((p_sub >= 0.10).mean()), 4),
            }

    # Runtime comparison table (Phase 7)
    rt_rows = []
    for m_name in methods:
        is_nn = m_name in {"M5_V10_D3_BIO", "M6a_InitOnly_Gibbs", "M6_Guided_Gibbs"}
        rt_rows.append({
            "Method": m_name,
            "Parameters": v10_params if is_nn else 0,
            "Transformer_Train_s_T4": round(v10_train_s, 2) if is_nn else 0.0,
            "Checkpoint_Load_s_CPU": round(ckpt_load_s, 4) if is_nn else 0.0,
            "Transformer_Infer_s_360seq": round(runtime_accum[m_name]["infer_s"], 4),
            "Classical_or_Gibbs_s_360seq": round(runtime_accum[m_name]["profile_or_gibbs_s"], 4),
            "Total_Inference_Runtime_s_360seq": round(runtime_accum[m_name]["total_s"], 4),
            "Per_Sequence_ms": round(1000.0 * runtime_accum[m_name]["total_s"] / 360.0, 2),
        })
    rt_df = pd.DataFrame(rt_rows)
    rt_df.to_csv(OUT_DIR / "runtime_comparison.csv", index=False)

    # =========================================================================
    # PHASE 8: DETAILED REAL ENCODE AUDIT (mono + dinuc shuffled controls)
    # =========================================================================
    enc_bg = compute_background_probabilities(enc_df["Sequence"].tolist())
    rng_s = np.random.default_rng(42)
    enc_audit_rows: list[dict[str, Any]] = []

    for tf in TFS:
        sub = enc_df[enc_df["TF_Name"] == tf].reset_index(drop=True)
        seqs = sub["Sequence"].tolist()
        ids = sub["Sequence_ID"].tolist()
        ref_ppm = profiles[tf].ppm
        w = int(ref_ppm.shape[1])
        ref_pwm = ppm_to_pwm(ref_ppm, enc_bg)
        summit_off = np.full(len(seqs), 64.0, dtype=np.float64)
        unif_d = expected_uniform_summit_distance(128, w, 64.0)

        mono_shuf = []
        for s in seqs:
            arr = list(s); rng_s.shuffle(arr); mono_shuf.append("".join(arr))
        dinuc_shuf = [dinuc_shuffle(s, rng_s) for s in seqs]

        g_res = gibbs_sampling(seqs, w, iterations=800, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        e_res = expectation_maximization(seqs, w, max_iterations=50, restarts=3, seed=42, sequence_ids=ids, background_probs=enc_bg, both_strands=True)
        pri = extract_transformer_priors(seqs, w, model, device="cpu")
        h_res = transformer_guided_gibbs(seqs, w, precomputed_priors=pri, iterations=800, restarts=3, seed=42, prior_weight=1.0, sequence_ids=ids, background_probs=enc_bg, both_strands=True)

        for m_name, starts, ppm, pwm, cons in [
            ("M2_JASPAR_PWM_Ref", [int(scan_sequence_pwm(s, ref_pwm, scan_reverse_complement=True)["best_start"]) for s in seqs], ref_ppm, ref_pwm, ppm_to_consensus(ref_ppm)),
            ("M3_Standard_Gibbs", [int(p["Predicted_Start"]) for p in g_res["predictions"]], g_res["PPM"], g_res["PWM"], g_res["Consensus_Motif"]),
            ("M4_EM", [int(p["Predicted_Start"]) for p in e_res["predictions"]], e_res["PPM"], e_res["PWM"], e_res["Consensus_Motif"]),
            ("M6_Guided_Gibbs", [int(p["Predicted_Start"]) for p in h_res["predictions"]], h_res["PPM"], h_res["PWM"], h_res["Consensus_Motif"]),
        ]:
            sim = compare_ppms(ppm, ref_ppm, min_overlap_fraction=0.80)
            sd = summit_distances(starts, [s + w for s in starts], summit_off)
            ssum = summarize_summit_distances(sd, within=(10, 20))
            thr75 = relative_score_threshold(pwm, relative=0.75)
            cov_r = float(motif_coverage([float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in seqs], thr75))
            cov_m = float(motif_coverage([float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in mono_shuf], thr75))
            cov_d = float(motif_coverage([float(scan_sequence_pwm(s, pwm, scan_reverse_complement=True)["best_score"]) for s in dinuc_shuf], thr75))
            enc_audit_rows.append({
                "TF_Name": tf, "Method": m_name, "Consensus": cons,
                "JASPAR_r": round(float(sim["pearson_r"]), 4) if sim["pearson_r"] is not None else None,
                "Orientation": sim["best_orientation"],
                "Shift": int(sim["best_shift"]),
                "Overlap_Len": int(sim["overlap_length"]),
                "Median_Summit_Dist": round(float(ssum["median"]), 2),
                "Uniform_Random_Dist": round(float(unif_d), 2),
                "Within_20bp_Rate": round(float(ssum["within_20bp_rate"]), 4),
                "Real_Cov_75pct": round(cov_r, 4),
                "MonoShuf_Cov_75pct": round(cov_m, 4),
                "DinucShuf_Cov_75pct": round(cov_d, 4),
            })

    enc_audit_df = pd.DataFrame(enc_audit_rows)
    enc_audit_df.to_csv(OUT_DIR / "encode_audit_detailed.csv", index=False)

    stats_payload = {
        "dependence_disclosure": (
            "Group-level transductive discovery (M3, M4, M6) estimates a shared PWM across the 120 test sequences "
            "of each TF family, introducing mild within-group dependence. Paired McNemar and bootstrap tests "
            "quantify sequence-level paired differences conditioned on the discovered group profile; mutation "
            "robustness variants (1,440 = 360 x 4) are repeated measures of the same 360 source test sequences "
            "and must not be treated as 1,440 independent samples."
        ),
        "paired_test_positives_360": paired_stats,
        "gc_robustness_test_positives": gc_breakdown,
        "hard_negative_category_breakdown_val_bio": neg_cat_breakdown,
        "encode_detailed_audit": enc_audit_rows,
    }
    (OUT_DIR / "statistical_analysis.json").write_text(json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8")

    # Plots
    gc_df = pd.DataFrame(gc_breakdown)
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    gc_df.pivot(index="GC_Bin", columns="Method", values="Exact_Start").reindex(["<0.45", "0.45-0.55", ">0.55"]).plot(kind="bar", ax=ax, rot=0)
    ax.set_title("Phase 7: Held-Out Test Exact Start Accuracy by GC Range")
    ax.set_ylabel("Exact Start Accuracy"); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(PLOT_DIR / "audit_gc_robustness.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    ax.barh(rt_df["Method"], rt_df["Transformer_Infer_s_360seq"], label="Transformer Inference (CPU)", color="#3498db")
    ax.barh(rt_df["Method"], rt_df["Classical_or_Gibbs_s_360seq"], left=rt_df["Transformer_Infer_s_360seq"], label="Classical / Gibbs Runtime", color="#2ecc71")
    ax.set_title("Phase 7: Inference Runtime Breakdown on 360 Test Positives (CPU)")
    ax.set_xlabel("Seconds"); ax.invert_yaxis(); ax.legend(); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(PLOT_DIR / "audit_runtime_breakdown.png", dpi=150); plt.close(fig)

    print("=== PHASE 6: PAIRED STATISTICAL TESTS (360 Held-Out Test Positives) ===")
    for k, v in paired_stats.items():
        mc = v["exact_start_mcnemar"]
        bt = v["exact_start_bootstrap_95ci"]
        print(f"  {k:14s}: diff={mc['diff']:+.4f} (95% CI [{bt['ci95_low']:+.4f}, {bt['ci95_high']:+.4f}]), n10={mc['n_a_only']}, n01={mc['n_b_only']}, p_raw={mc['exact_mcnemar_p']:.3e}, p_holm={mc['holm_bonferroni_p']:.3e}, h={mc['cohen_h']:+.3f}")
    print("\n=== PHASE 7: RUNTIME COMPARISON ===")
    print(rt_df.to_string(index=False))
    print("\n=== PHASE 8: ENCODE DETAILED AUDIT (Mono + Dinuc Shuffled Controls) ===")
    print(enc_audit_df[["TF_Name", "Method", "JASPAR_r", "Orientation", "Shift", "Overlap_Len", "Median_Summit_Dist", "Real_Cov_75pct", "MonoShuf_Cov_75pct", "DinucShuf_Cov_75pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
