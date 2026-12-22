"""Unit tests for Stage 5 shared evaluation infrastructure."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    base_level_metrics,
    build_evaluation_frame,
    compare_ppms,
    confusion_counts,
    evaluate_frame,
    evaluate_localization,
    expected_uniform_summit_distance,
    mask_to_interval,
    metrics_from_counts,
    motif_coverage,
    pearson_correlation,
    relative_score_threshold,
    reverse_complement_ppm,
    select_threshold_by_f1,
    sequence_iou,
    summarize_runtimes,
    summarize_seed_runs,
    summit_distances,
    time_call,
)


def test_confusion_matrix_hand_calculated() -> None:
    true = np.array([0, 1, 1, 1, 0, 0, 0, 0])
    pred = np.array([0, 0, 1, 1, 1, 1, 0, 0])
    c = confusion_counts(true, pred)
    assert c == {"TP": 2, "TN": 3, "FP": 2, "FN": 1}
    m = metrics_from_counts(c["TP"], c["TN"], c["FP"], c["FN"])
    assert math.isclose(m["accuracy"], 5 / 8)
    assert math.isclose(m["precision"], 2 / 4)
    assert math.isclose(m["recall"], 2 / 3)
    assert math.isclose(m["f1"], 2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert math.isclose(m["iou"], 2 / 5)
    with pytest.raises(ValueError):
        confusion_counts(np.zeros(3), np.zeros(4))


def test_empty_masks_and_zero_division() -> None:
    empty = np.zeros(10)
    # Both empty -> perfect agreement convention
    m = base_level_metrics(empty, empty)
    assert m["precision"] == m["recall"] == m["f1"] == m["iou"] == 1.0
    assert sequence_iou(empty, empty) == 1.0
    # Negative with false positive -> zero metrics, no division error
    fp_pred = np.zeros(10)
    fp_pred[2:5] = 1
    m_fp = base_level_metrics(empty, fp_pred)
    assert m_fp["precision"] == 0.0 and m_fp["recall"] == 0.0 and m_fp["f1"] == 0.0 and m_fp["iou"] == 0.0
    # Positive with no prediction
    true = np.zeros(10)
    true[3:6] = 1
    m_miss = base_level_metrics(true, empty)
    assert m_miss["precision"] == 0.0 and m_miss["recall"] == 0.0 and m_miss["iou"] == 0.0
    assert mask_to_interval(empty) == (-1, -1)


def test_mask_to_interval_longest_run() -> None:
    m = np.array([1, 0, 1, 1, 1, 0, 1, 1, 0])
    assert mask_to_interval(m) == (2, 5)


def test_localization_negatives_and_position_error() -> None:
    L = 20
    true = np.zeros((4, L), dtype=np.int8)
    pred = np.zeros((4, L), dtype=np.int8)
    # Seq 0: positive [5,11), predicted [7,13) -> matched, error 2
    true[0, 5:11] = 1
    pred[0, 7:13] = 1
    # Seq 1: positive [0,6), predicted none -> missed (no prediction)
    true[1, 0:6] = 1
    # Seq 2: negative, predicted [3,6) -> false positive sequence
    pred[2, 3:6] = 1
    # Seq 3: negative, nothing predicted -> correct rejection
    res = evaluate_localization(true, pred)

    assert res["n_positive"] == 2 and res["n_negative"] == 2
    pos = res["positive_localization"]
    assert pos["n_matched"] == 1
    assert pos["n_missed"] == 1 and pos["n_missed_no_prediction"] == 1
    assert pos["mean_abs_start_error_matched"] == 2.0
    assert pos["exact_start_accuracy"] == 0.0
    assert pos["motif_detection_rate"] == 0.5
    # Localization IoU on positives: seq0 = 4/8, seq1 = 0
    assert math.isclose(pos["mean_localization_iou"], (4 / 8 + 0.0) / 2)

    neg = res["negative_analysis"]
    assert neg["n_false_positive_sequences"] == 1
    assert neg["false_positive_sequence_rate"] == 0.5
    assert math.isclose(neg["mean_false_positive_bases_per_negative"], 1.5)

    seq = res["sequence_level"]
    assert (seq["TP"], seq["FN"], seq["FP"], seq["TN"]) == (1, 1, 1, 1)

    allb = res["base_level_all"]
    assert (allb["TP"], allb["FP"], allb["FN"]) == (4, 5, 8)


def test_wrong_location_is_missed_not_position_error() -> None:
    true = np.zeros((1, 30))
    pred = np.zeros((1, 30))
    true[0, 0:5] = 1
    pred[0, 20:25] = 1
    pos = evaluate_localization(true, pred)["positive_localization"]
    assert pos["n_matched"] == 0 and pos["n_missed_wrong_location"] == 1
    assert pos["mean_abs_start_error_matched"] is None


def test_adapter_frame_and_evaluate() -> None:
    truth = pd.DataFrame(
        {
            "Sequence_ID": ["A", "B", "C"],
            "TF_Name": ["MAX", "MAX", "NONE"],
            "Motif_Start": [2, 4, -1],
            "Motif_End": [8, 10, -1],
        }
    )
    preds = [
        {"Sequence_ID": "A", "Predicted_Start": 2, "Predicted_End": 8, "Predicted_Motif": "CACGTG", "Strand": "-", "Score": 9.0},
        {"Sequence_ID": "C", "Predicted_Start": 0, "Predicted_End": 6, "Predicted_Motif": "AAAAAA", "Strand": "+", "Score": 1.0},
    ]
    frame = build_evaluation_frame(preds, truth, algorithm="PWM")
    assert list(frame.columns[:11]) == [
        "Sequence_ID", "Algorithm", "TF_Name", "True_Start", "True_End", "Predicted_Start",
        "Predicted_End", "Predicted_Motif", "Strand", "Score", "Runtime",
    ]
    row_b = frame[frame["Sequence_ID"] == "B"].iloc[0]
    assert row_b["Predicted_Start"] == -1 and row_b["Strand"] == "."
    res = evaluate_frame(frame, seq_length=12)
    assert res["positive_localization"]["exact_start_accuracy"] == 0.5
    assert res["negative_analysis"]["n_false_positive_sequences"] == 1


def test_select_threshold_by_f1_validation_only_logic() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.75])
    labels = np.array([1, 1, 1, 0, 0, 0])
    best = select_threshold_by_f1(scores, labels)
    # thr <= 0.7: TP=3, FP=1 -> F1 = 6/7 (best); thr in (0.75, 0.8]: TP=2, FP=0 -> F1 = 0.8
    assert math.isclose(best["f1"], 6 / 7)
    assert math.isclose(best["threshold"], 0.45)  # midpoint between 0.2 and 0.7
    grid = select_threshold_by_f1(scores, labels, candidate_thresholds=[0.5, 0.78])
    assert grid["threshold"] == 0.5
    with pytest.raises(ValueError):
        select_threshold_by_f1(scores, np.ones(6))


def test_reverse_complement_profile_match() -> None:
    ref = np.array(
        [
            [0.7, 0.1, 0.1, 0.1, 0.6],
            [0.1, 0.7, 0.1, 0.2, 0.1],
            [0.1, 0.1, 0.7, 0.1, 0.2],
            [0.1, 0.1, 0.1, 0.6, 0.1],
        ]
    )
    query = reverse_complement_ppm(ref)
    res = compare_ppms(query, ref)
    assert res["best_orientation"] == "-"
    assert res["best_shift"] == 0
    assert math.isclose(res["pearson_r"], 1.0, abs_tol=1e-12)
    assert res["overlap_length"] == 5 and res["consensus_similarity"] == 1.0


def test_shifted_profile_similarity_and_min_overlap() -> None:
    rng = np.random.default_rng(0)
    big = rng.dirichlet(np.ones(4) * 0.3, size=14).T  # (4, 14)
    ref = big[:, 0:10]
    query = big[:, 1:11]  # query col j == ref col j + 1
    res = compare_ppms(query, ref)
    assert res["best_orientation"] == "+"
    assert res["best_shift"] == 1
    assert res["overlap_length"] == 9
    assert math.isclose(res["pearson_r"], 1.0, abs_tol=1e-12)
    # Unshifted comparison is clearly worse
    assert res["forward_unshifted_r"] is None or res["forward_unshifted_r"] < 0.99
    # Shift of 3 (overlap 7/10 < 80%) must be rejected
    q3 = big[:, 3:13]
    res3 = compare_ppms(q3, ref)
    assert res3["best_shift"] != 3
    assert res3["overlap_length"] >= 8 or res3["defined"] is False
    # Relaxing the minimum overlap recovers the exact shift-3 alignment
    relaxed = compare_ppms(q3, ref, min_overlap_fraction=0.7)
    assert relaxed["best_shift"] == 3 and relaxed["overlap_length"] == 7


def test_constant_profile_is_undefined() -> None:
    uniform = np.full((4, 6), 0.25)
    ref = np.eye(4)[:, [0, 1, 2, 3, 0, 1]] * 0.9 + 0.025
    res = compare_ppms(uniform, ref)
    assert res["defined"] is False and res["pearson_r"] is None
    assert pearson_correlation(np.ones(5), np.arange(5)) is None


def test_runtime_aggregation_and_seed_summary() -> None:
    s = summarize_runtimes([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["min"] == 1.0 and s["max"] == 3.0
    assert math.isclose(s["std"], 1.0)  # sample std (ddof=1)
    assert summarize_runtimes([5.0])["std"] == 0.0
    result, seconds = time_call(lambda x: x * 2, 21)
    assert result == 42 and seconds >= 0.0
    runs = [{"seed": 42, "iou": 0.5}, {"seed": 43, "iou": 0.7}]
    agg = summarize_seed_runs(runs, ["iou"])
    assert agg["seeds"] == [42, 43]
    assert math.isclose(agg["summary"]["iou"]["mean"], 0.6)


def test_encode_helpers() -> None:
    d = summit_distances([60, -1], [66, -1], [64, 64])
    assert d[0] == 1.0 and np.isnan(d[1])
    exp_d = expected_uniform_summit_distance(128, 6, 64.0)
    assert 30.0 < exp_d < 33.0
    pwm = np.array([[1.0, -1.0], [0.0, 2.0], [-2.0, 0.0], [0.5, 0.5]])
    # min = -2 + -1 = -3, max = 1 + 2 = 3 -> 0.8 relative = -3 + 0.8 * 6 = 1.8
    assert math.isclose(relative_score_threshold(pwm, 0.8), 1.8)
    assert motif_coverage([1.0, 2.0, 3.0], 1.8) == pytest.approx(2 / 3)
