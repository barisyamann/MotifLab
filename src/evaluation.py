"""Stage 5 — Shared evaluation infrastructure for MotifLab (M1–M5).

This module is intentionally NumPy-only (PyTorch is imported lazily only for
optional device synchronization) so that classical and neural methods are
evaluated with exactly the same code.

1. Base-level motif localization metrics (binary masks, shape ``(N, L)``)
   -----------------------------------------------------------------------
       Precision = TP / (TP + FP)
       Recall    = TP / (TP + FN)
       F1        = 2 * Precision * Recall / (Precision + Recall)
       IoU       = TP / (TP + FP + FN)
       Accuracy  = (TP + TN) / (TP + TN + FP + FN)

   Zero-division convention (documented and tested):
       * If the true AND predicted masks are both empty (``TP + FP + FN == 0``),
         Precision = Recall = F1 = IoU = 1.0 (perfect agreement on motif absence).
         This only occurs for correctly rejected negative sequences when metrics are
         computed per sequence; aggregated (micro) metrics over a dataset that
         contains positives never hit this case.
       * Otherwise, any metric whose denominator is zero is defined as 0.0.

   Positive sequences additionally receive a per-sequence *localization IoU*
   (macro mean over positives only), so that the trivially perfect empty/empty
   negatives never inflate localization quality.

2. Interval-level metrics
   -----------------------
   Each mask is summarized by its longest contiguous run of 1s ``[start, end)``.
   A true motif is *detected/matched* when the predicted interval overlaps it by
   at least one base. ``Position_Error = |Predicted_Start - True_Start|`` is
   computed ONLY for matched motifs; missed motifs (no prediction, or prediction
   without overlap) are counted separately.

3. Motif profile similarity (PPM vs. PPM)
   ---------------------------------------
   Pearson correlation of flattened overlapping PPM columns, evaluated for the
   forward and reverse-complement orientation of the query over all alignment
   shifts whose overlap covers at least ``min_overlap_fraction`` (default 0.80)
   of the LONGER profile. Constant (zero-variance) profiles yield an undefined
   correlation (``None``) instead of NaN.

4. Runtime & stability helpers (``perf_counter`` with optional CUDA/MPS sync).

5. ENCODE helpers (no base-level labels): summit distance, label-free relative
   PWM score threshold and motif coverage.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.dna_utils import create_motif_mask
from src.jaspar_loader import ppm_to_consensus

EVALUATION_COLUMNS = [
    "Sequence_ID",
    "Algorithm",
    "TF_Name",
    "True_Start",
    "True_End",
    "Predicted_Start",
    "Predicted_End",
    "Predicted_Motif",
    "Strand",
    "Score",
    "Runtime",
]


# ---------------------------------------------------------------------------
# 1. Confusion matrix and base-level metrics
# ---------------------------------------------------------------------------
def _as_bool_array(mask: Any) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.size == 0:
        raise ValueError("Mask arrays must not be empty.")
    return arr.astype(bool)


def confusion_counts(true_mask: Any, pred_mask: Any) -> dict[str, int]:
    """Count base-level TP, TN, FP, FN between two binary masks of identical shape."""
    t = _as_bool_array(true_mask)
    p = _as_bool_array(pred_mask)
    if t.shape != p.shape:
        raise ValueError(f"Mask shape mismatch: true {t.shape} vs predicted {p.shape}.")
    return {
        "TP": int(np.sum(t & p)),
        "TN": int(np.sum(~t & ~p)),
        "FP": int(np.sum(~t & p)),
        "FN": int(np.sum(t & ~p)),
    }


def metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict[str, float]:
    """Compute Accuracy, Precision, Recall, F1, IoU with the documented zero-division rules."""
    total = tp + tn + fp + fn
    if total <= 0:
        raise ValueError("Confusion counts must sum to a positive number.")
    accuracy = (tp + tn) / total

    if tp + fp + fn == 0:
        # Both masks empty: perfect agreement on motif absence.
        return {"accuracy": accuracy, "precision": 1.0, "recall": 1.0, "f1": 1.0, "iou": 1.0}

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn)
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "iou": iou}


def base_level_metrics(true_masks: Any, pred_masks: Any) -> dict[str, float | int]:
    """Micro-averaged base-level confusion counts plus metrics."""
    counts = confusion_counts(true_masks, pred_masks)
    out: dict[str, float | int] = dict(counts)
    out.update(metrics_from_counts(counts["TP"], counts["TN"], counts["FP"], counts["FN"]))
    return out


def sequence_iou(true_mask: Any, pred_mask: Any) -> float:
    """Per-sequence IoU (1.0 when both masks are empty, by convention)."""
    c = confusion_counts(true_mask, pred_mask)
    return metrics_from_counts(c["TP"], c["TN"], c["FP"], c["FN"])["iou"]


# ---------------------------------------------------------------------------
# 2. Interval-level metrics
# ---------------------------------------------------------------------------
def mask_to_interval(mask: Any) -> tuple[int, int]:
    """Return the longest contiguous run of 1s as ``[start, end)``; ``(-1, -1)`` if empty.

    Ties between equally long runs are resolved in favour of the left-most run.
    """
    arr = np.asarray(mask).astype(bool).ravel()
    if not arr.any():
        return -1, -1
    padded = np.concatenate([[False], arr, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    best = int(np.argmax(lengths))
    return int(starts[best]), int(ends[best])


def interval_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Number of overlapping bases between two ``[start, end)`` intervals (0 if either is empty)."""
    if a_start < 0 or b_start < 0 or a_end <= a_start or b_end <= b_start:
        return 0
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def evaluate_localization(
    true_masks: Any,
    pred_masks: Any,
    true_intervals: Sequence[tuple[int, int]] | None = None,
    pred_intervals: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Evaluate motif localization with base-level, sequence-level and interval-level metrics.

    Args:
        true_masks: Binary array ``(N, L)`` of ground-truth motif bases.
        pred_masks: Binary array ``(N, L)`` of predicted motif bases.
        true_intervals / pred_intervals: Optional explicit ``[start, end)`` per sequence.
            If omitted they are derived with ``mask_to_interval``.

    Returns:
        Nested dictionary of JSON-serializable metrics.
    """
    t = _as_bool_array(true_masks)
    p = _as_bool_array(pred_masks)
    if t.ndim == 1:
        t = t[np.newaxis, :]
        p = p[np.newaxis, :]
    if t.shape != p.shape:
        raise ValueError(f"Mask shape mismatch: true {t.shape} vs predicted {p.shape}.")
    n_seq = t.shape[0]

    t_int = list(true_intervals) if true_intervals is not None else [mask_to_interval(m) for m in t]
    p_int = list(pred_intervals) if pred_intervals is not None else [mask_to_interval(m) for m in p]
    if len(t_int) != n_seq or len(p_int) != n_seq:
        raise ValueError("Interval lists must match the number of sequences.")

    is_pos = t.any(axis=1)
    pred_any = p.any(axis=1)
    n_pos = int(is_pos.sum())
    n_neg = int(n_seq - n_pos)

    result: dict[str, Any] = {
        "n_sequences": int(n_seq),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "base_level_all": base_level_metrics(t, p),
    }

    # Sequence-level motif presence detection (positive vs. negative sequences)
    seq_counts = {
        "TP": int(np.sum(is_pos & pred_any)),
        "TN": int(np.sum(~is_pos & ~pred_any)),
        "FP": int(np.sum(~is_pos & pred_any)),
        "FN": int(np.sum(is_pos & ~pred_any)),
    }
    seq_metrics: dict[str, Any] = dict(seq_counts)
    seq_metrics.update(metrics_from_counts(**{k.lower(): v for k, v in seq_counts.items()}))
    result["sequence_level"] = seq_metrics

    # Positive-only localization quality
    if n_pos > 0:
        tp_ = t[is_pos]
        pp_ = p[is_pos]
        per_seq_iou = np.array([sequence_iou(a, b) for a, b in zip(tp_, pp_)], dtype=np.float64)
        pos_idx = np.flatnonzero(is_pos)

        matched_errors: list[int] = []
        exact_start = 0
        no_prediction = 0
        wrong_location = 0
        for i in pos_idx:
            ts, te = t_int[i]
            ps, pe = p_int[i]
            if ps < 0:
                no_prediction += 1
                continue
            if ps == ts:
                exact_start += 1
            if interval_overlap(ts, te, ps, pe) > 0:
                matched_errors.append(abs(ps - ts))
            else:
                wrong_location += 1

        n_matched = len(matched_errors)
        result["positive_localization"] = {
            "base_level_positive_only": base_level_metrics(tp_, pp_),
            "mean_localization_iou": float(per_seq_iou.mean()),
            "median_localization_iou": float(np.median(per_seq_iou)),
            "iou_ge_0_5_rate": float(np.mean(per_seq_iou >= 0.5)),
            "motif_detection_rate": n_matched / n_pos,
            "exact_start_accuracy": exact_start / n_pos,
            "n_matched": n_matched,
            "n_missed": n_pos - n_matched,
            "n_missed_no_prediction": no_prediction,
            "n_missed_wrong_location": wrong_location,
            "mean_abs_start_error_matched": float(np.mean(matched_errors)) if n_matched else None,
            "median_abs_start_error_matched": float(np.median(matched_errors)) if n_matched else None,
            "max_abs_start_error_matched": int(np.max(matched_errors)) if n_matched else None,
        }
    else:
        result["positive_localization"] = None

    # Negative-only false positive analysis
    if n_neg > 0:
        tn_ = t[~is_pos]
        pn_ = p[~is_pos]
        fp_bases = pn_.sum(axis=1)
        neg_counts = confusion_counts(tn_, pn_)
        result["negative_analysis"] = {
            "false_positive_sequence_rate": float(np.mean(fp_bases > 0)),
            "n_false_positive_sequences": int(np.sum(fp_bases > 0)),
            "mean_false_positive_bases_per_negative": float(fp_bases.mean()),
            "base_level_specificity": neg_counts["TN"] / (neg_counts["TN"] + neg_counts["FP"]),
            # Per-sequence IoU convention: empty/empty == 1.0, so this equals 1 - FP sequence rate.
            "empty_mask_agreement_rate": float(np.mean(fp_bases == 0)),
        }
    else:
        result["negative_analysis"] = None

    return result


# ---------------------------------------------------------------------------
# Adapter: M1–M4 standardized predictions -> common evaluation frame / masks
# ---------------------------------------------------------------------------
def build_evaluation_frame(
    predictions: Sequence[dict[str, Any]] | pd.DataFrame,
    truth_df: pd.DataFrame,
    algorithm: str | None = None,
) -> pd.DataFrame:
    """Join standardized algorithm predictions with ground-truth coordinates.

    ``truth_df`` must contain ``Sequence_ID``, ``Motif_Start``, ``Motif_End`` and
    ``TF_Name``. Sequences without a prediction row receive ``Predicted_Start = -1``.
    """
    pred = pd.DataFrame(list(predictions)) if not isinstance(predictions, pd.DataFrame) else predictions.copy()
    if "Sequence_ID" not in pred.columns:
        raise ValueError("predictions must contain a 'Sequence_ID' field.")
    truth = truth_df[["Sequence_ID", "TF_Name", "Motif_Start", "Motif_End"]].rename(
        columns={"Motif_Start": "True_Start", "Motif_End": "True_End"}
    )
    pred = pred.drop(columns=[c for c in ("TF_Name", "True_Start", "True_End") if c in pred.columns])
    merged = truth.merge(pred, on="Sequence_ID", how="left")

    defaults: dict[str, Any] = {
        "Algorithm": algorithm or "",
        "Predicted_Start": -1,
        "Predicted_End": -1,
        "Predicted_Motif": "",
        "Strand": ".",
        "Score": np.nan,
        "Runtime": np.nan,
    }
    for col, val in defaults.items():
        if col not in merged.columns:
            merged[col] = val
        elif not (isinstance(val, float) and np.isnan(val)):
            merged[col] = merged[col].fillna(val)
    if algorithm is not None:
        merged["Algorithm"] = algorithm
    merged["Predicted_Start"] = merged["Predicted_Start"].astype(int)
    merged["Predicted_End"] = merged["Predicted_End"].astype(int)
    merged["True_Start"] = merged["True_Start"].astype(int)
    merged["True_End"] = merged["True_End"].astype(int)
    extra = [c for c in merged.columns if c not in EVALUATION_COLUMNS]
    return merged[EVALUATION_COLUMNS + extra]


def frame_to_masks(frame: pd.DataFrame, seq_length: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert True/Predicted ``[start, end)`` columns (forward coordinates) to binary masks."""
    true_masks = np.stack(
        [create_motif_mask(seq_length, int(s), int(e)) for s, e in zip(frame["True_Start"], frame["True_End"])]
    )
    pred_masks = np.stack(
        [
            create_motif_mask(seq_length, int(s), int(e)) if int(s) >= 0 else np.zeros(seq_length, dtype=np.int8)
            for s, e in zip(frame["Predicted_Start"], frame["Predicted_End"])
        ]
    )
    return true_masks, pred_masks


def evaluate_frame(frame: pd.DataFrame, seq_length: int) -> dict[str, Any]:
    """Evaluate a standardized evaluation frame (see ``build_evaluation_frame``)."""
    true_masks, pred_masks = frame_to_masks(frame, seq_length)
    t_int = [(int(s), int(e)) for s, e in zip(frame["True_Start"], frame["True_End"])]
    p_int = [(int(s), int(e)) for s, e in zip(frame["Predicted_Start"], frame["Predicted_End"])]
    return evaluate_localization(true_masks, pred_masks, t_int, p_int)


# ---------------------------------------------------------------------------
# Threshold selection (validation data only)
# ---------------------------------------------------------------------------
def select_threshold_by_f1(
    scores: Any,
    labels: Any,
    candidate_thresholds: Sequence[float] | None = None,
) -> dict[str, float]:
    """Select the decision threshold (``score >= threshold``) maximizing F1.

    Ties are broken by balanced accuracy, then by the lowest threshold. Must only be
    called with VALIDATION scores/labels. When ``candidate_thresholds`` is ``None``, the
    candidates are midpoints between consecutive unique scores plus both outer edges.
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).astype(bool).ravel()
    if s.size == 0 or s.size != y.size:
        raise ValueError("scores and labels must be non-empty and of equal length.")
    if not (y.any() and (~y).any()):
        raise ValueError("Threshold selection requires both positive and negative labels.")

    if candidate_thresholds is None:
        uniq = np.unique(s)
        if uniq.size == 1:
            cands = uniq
        else:
            mids = 0.5 * (uniq[:-1] + uniq[1:])
            cands = np.concatenate([uniq[:1] - 1e-6, mids, uniq[-1:] + 1e-6])
    else:
        cands = np.sort(np.asarray(candidate_thresholds, dtype=np.float64))

    pos_sorted = np.sort(s[y])
    neg_sorted = np.sort(s[~y])
    n_pos, n_neg = pos_sorted.size, neg_sorted.size
    tp_arr = n_pos - np.searchsorted(pos_sorted, cands, side="left")
    fp_arr = n_neg - np.searchsorted(neg_sorted, cands, side="left")

    best = {"threshold": float(cands[0]), "f1": -1.0, "precision": 0.0, "recall": 0.0, "balanced_accuracy": -1.0}
    for thr, tp, fp in zip(cands, tp_arr, fp_arr):
        tp, fp = int(tp), int(fp)
        tn = n_neg - fp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / n_pos
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        bal = 0.5 * (rec + tn / n_neg)
        if (f1 > best["f1"]) or (np.isclose(f1, best["f1"]) and bal > best["balanced_accuracy"]):
            best = {"threshold": float(thr), "f1": f1, "precision": prec, "recall": rec, "balanced_accuracy": bal}
    return best


# ---------------------------------------------------------------------------
# 3. Motif profile similarity
# ---------------------------------------------------------------------------
def reverse_complement_ppm(ppm: Any) -> np.ndarray:
    """Reverse-complement a ``(4, W)`` matrix ordered ``[A, C, G, T]``."""
    arr = np.asarray(ppm, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError(f"PPM must have shape (4, W), got {arr.shape}.")
    return arr[::-1, ::-1].copy()


def pearson_correlation(a: Any, b: Any) -> float | None:
    """Pearson correlation of two equally sized arrays; ``None`` if either is constant."""
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        raise ValueError("Arrays must have equal size >= 2.")
    xc = x - x.mean()
    yc = y - y.mean()
    denom = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
    if denom <= 1e-15:
        return None
    return float(np.clip(np.dot(xc, yc) / denom, -1.0, 1.0))


def _aligned_columns(w_query: int, w_ref: int, shift: int) -> tuple[int, int]:
    """Reference column range ``[begin, end)`` overlapped when query col j aligns to ref col j + shift."""
    begin = max(0, shift)
    end = min(w_ref, w_query + shift)
    return begin, end


def compare_ppms(
    query_ppm: Any,
    reference_ppm: Any,
    min_overlap_fraction: float = 0.8,
    max_shift: int | None = None,
) -> dict[str, Any]:
    """Compare a discovered PPM with a reference PPM over orientations and alignment shifts.

    Shift convention: query column ``j`` is aligned to reference column ``j + shift``.
    Only alignments with ``overlap_length >= ceil(min_overlap_fraction * max(Wq, Wr))``
    are considered, preventing artificially high correlations from tiny overlaps.

    Selection: highest Pearson r; ties -> longer overlap, then smaller ``|shift|``,
    then forward orientation.
    """
    q = np.asarray(query_ppm, dtype=np.float64)
    r = np.asarray(reference_ppm, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] != 4 or r.ndim != 2 or r.shape[0] != 4:
        raise ValueError("Both PPMs must have shape (4, W).")
    if not (0.0 < min_overlap_fraction <= 1.0):
        raise ValueError("min_overlap_fraction must be in (0, 1].")
    wq, wr = q.shape[1], r.shape[1]
    min_overlap = max(1, int(math.ceil(min_overlap_fraction * max(wq, wr) - 1e-9)))
    ref_cons = ppm_to_consensus(r)

    per_orientation: dict[str, dict[str, Any]] = {}
    unshifted: dict[str, float | None] = {}
    candidates: list[tuple[float, int, int, int, str]] = []

    for orient, mat in (("+", q), ("-", reverse_complement_ppm(q))):
        best_o: dict[str, Any] = {"pearson_r": None, "shift": None, "overlap_length": 0}
        unshifted[orient] = None
        for shift in range(-(wq - 1), wr):
            if max_shift is not None and abs(shift) > max_shift:
                continue
            begin, end = _aligned_columns(wq, wr, shift)
            overlap = end - begin
            if overlap < min_overlap or overlap < 1:
                continue
            corr = pearson_correlation(mat[:, begin - shift : end - shift], r[:, begin:end])
            if shift == 0:
                unshifted[orient] = corr
            if corr is None:
                continue
            candidates.append((corr, overlap, -abs(shift), 1 if orient == "+" else 0, orient + str(shift)))
            cur = best_o["pearson_r"]
            if (
                cur is None
                or corr > cur + 1e-12
                or (abs(corr - cur) <= 1e-12 and (overlap, -abs(shift)) > (best_o["overlap_length"], -abs(best_o["shift"])))
            ):
                best_o = {"pearson_r": corr, "shift": shift, "overlap_length": overlap}
        per_orientation[orient] = best_o

    out: dict[str, Any] = {
        "min_overlap_fraction": float(min_overlap_fraction),
        "min_overlap_length": int(min_overlap),
        "reference_consensus": ref_cons,
        "forward_unshifted_r": unshifted["+"],
        "reverse_complement_unshifted_r": unshifted["-"],
        "best_forward": per_orientation["+"],
        "best_reverse_complement": per_orientation["-"],
    }
    if not candidates:
        out.update(
            {
                "defined": False,
                "pearson_r": None,
                "best_orientation": None,
                "best_shift": None,
                "overlap_length": 0,
                "overlap_fraction": 0.0,
                "consensus_similarity": None,
                "query_consensus_oriented": ppm_to_consensus(q),
            }
        )
        return out

    best = max(candidates, key=lambda c: (round(c[0], 12), c[1], c[2], c[3]))
    best_orient = best[4][0]
    best_shift = int(best[4][1:])
    mat = q if best_orient == "+" else reverse_complement_ppm(q)
    begin, end = _aligned_columns(wq, wr, best_shift)
    q_cons = ppm_to_consensus(mat)
    q_seg = q_cons[begin - best_shift : end - best_shift]
    r_seg = ref_cons[begin:end]
    matches = sum(1 for a, b in zip(q_seg, r_seg) if a == b)
    out.update(
        {
            "defined": True,
            "pearson_r": float(best[0]),
            "best_orientation": best_orient,
            "best_shift": best_shift,
            "overlap_length": int(end - begin),
            "overlap_fraction": float((end - begin) / max(wq, wr)),
            "consensus_similarity": float(matches / (end - begin)),
            "query_consensus_oriented": q_cons,
        }
    )
    return out


# ---------------------------------------------------------------------------
# 4. Runtime & stability
# ---------------------------------------------------------------------------
def synchronize_device(device: Any = None) -> None:
    """Block until queued GPU work finishes (CUDA / MPS); no-op on CPU or ``None``."""
    if device is None:
        return
    dev_type = getattr(device, "type", str(device))
    if dev_type not in ("cuda", "mps"):
        return
    import torch  # lazy import keeps this module NumPy-only for classical use

    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif dev_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def time_call(fn: Callable[..., Any], *args: Any, device: Any = None, **kwargs: Any) -> tuple[Any, float]:
    """Run ``fn`` and return ``(result, seconds)`` measured with ``time.perf_counter``."""
    synchronize_device(device)
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    synchronize_device(device)
    return result, time.perf_counter() - t0


def summarize_values(values: Sequence[float]) -> dict[str, float | int | None]:
    """Mean, sample standard deviation (ddof=1; 0.0 for n=1), min and max."""
    arr = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def summarize_runtimes(runtimes: Sequence[float]) -> dict[str, float | int | None]:
    """Alias of ``summarize_values`` for runtime lists (seconds)."""
    return summarize_values(runtimes)


def summarize_seed_runs(runs: Sequence[dict[str, Any]], metric_keys: Sequence[str]) -> dict[str, Any]:
    """Keep every per-seed record and aggregate the requested scalar metrics across seeds."""
    if not runs:
        raise ValueError("runs must not be empty.")
    summary = {key: summarize_values([run.get(key) for run in runs]) for key in metric_keys}
    return {"seeds": [run.get("seed") for run in runs], "per_seed": list(runs), "summary": summary}


# ---------------------------------------------------------------------------
# 5. ENCODE helpers (no base-level ground truth available)
# ---------------------------------------------------------------------------
def summit_distances(pred_starts: Any, pred_ends: Any, summit_offsets: Any) -> np.ndarray:
    """Absolute distance between predicted motif centre ``(start + end) / 2`` and peak summit offset."""
    s = np.asarray(pred_starts, dtype=np.float64)
    e = np.asarray(pred_ends, dtype=np.float64)
    off = np.asarray(summit_offsets, dtype=np.float64)
    valid = s >= 0
    out = np.full(s.shape, np.nan)
    out[valid] = np.abs(0.5 * (s[valid] + e[valid]) - off[valid])
    return out


def expected_uniform_summit_distance(seq_length: int, motif_length: int, summit_offset: float) -> float:
    """Expected summit distance if motif starts were uniformly random (null reference)."""
    starts = np.arange(seq_length - motif_length + 1, dtype=np.float64)
    return float(np.mean(np.abs(starts + motif_length / 2.0 - summit_offset)))


def summarize_summit_distances(distances: Any, within: Sequence[int] = (10, 20)) -> dict[str, Any]:
    d = np.asarray(distances, dtype=np.float64)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": int(d.size), "mean": float(d.mean()), "median": float(np.median(d))}
    for w in within:
        out[f"within_{w}bp_rate"] = float(np.mean(d <= w))
    return out


def relative_score_threshold(pwm: Any, relative: float = 0.8) -> float:
    """Label-free PWM threshold: ``min_score + relative * (max_score - min_score)``."""
    arr = np.asarray(pwm, dtype=np.float64)
    if not (0.0 <= relative <= 1.0):
        raise ValueError("relative must be in [0, 1].")
    lo = float(arr.min(axis=0).sum())
    hi = float(arr.max(axis=0).sum())
    return lo + relative * (hi - lo)


def motif_coverage(best_scores: Any, threshold: float) -> float:
    """Fraction of sequences whose best motif score reaches ``threshold``."""
    s = np.asarray(best_scores, dtype=np.float64)
    if s.size == 0:
        return 0.0
    return float(np.mean(s >= threshold))


# ---------------------------------------------------------------------------
# 6. PR-AUC & Candidate-Window Ranking Metrics (for Gibbs Initialization)
# ---------------------------------------------------------------------------
def compute_pr_auc(y_true: Any, y_scores: Any) -> float:
    """Compute exact area under the Precision-Recall curve (average precision, NumPy-only)."""
    y = np.asarray(y_true).astype(bool).ravel()
    s = np.asarray(y_scores, dtype=np.float64).ravel()
    if y.size == 0 or y.size != s.size:
        raise ValueError("y_true and y_scores must be non-empty and of equal length.")
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    # Group tied scores together so step integration is exact
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idxs]
    fps = (1.0 + threshold_idxs) - tps

    recalls = tps / float(n_pos)
    precisions = tps / (tps + fps)
    recalls_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recalls_prev) * precisions))


def random_window_baseline(seq_length: int, motif_length: int) -> dict[str, float]:
    """Exact analytical random-window baseline for candidate-start ranking.

    For ``M = seq_length - motif_length + 1`` uniformly distributed candidate windows:
        - Top-k accuracy = ``min(1.0, k / M)``
        - Expected |U1 - U2| for independent discrete uniform U1, U2 in ``{0..M-1}``:
          ``E[|U1 - U2|] = (M^2 - 1) / (3 * M)``
        - Expected rank (1-based) = ``(M + 1) / 2``
    """
    m = seq_length - motif_length + 1
    if m < 1:
        raise ValueError(f"motif_length ({motif_length}) exceeds seq_length ({seq_length}).")
    return {
        "num_windows": int(m),
        "top1_accuracy": round(min(1.0, 1.0 / m), 4),
        "top3_accuracy": round(min(1.0, 3.0 / m), 4),
        "top5_accuracy": round(min(1.0, 5.0 / m), 4),
        "window_mae": round((m * m - 1.0) / (3.0 * m), 3),
        "expected_rank": round((m + 1.0) / 2.0, 3),
    }


def evaluate_window_ranking(
    window_scores_list: Sequence[np.ndarray],
    true_starts: Sequence[int],
    motif_lengths: Sequence[int],
    seq_length: int = 128,
) -> dict[str, float]:
    """Evaluate candidate-window ranking metrics on positive sequences.

    Each entry ``window_scores_list[i]`` has length ``seq_length - motif_lengths[i] + 1``
    so every candidate window is guaranteed within ``[0, seq_length]``.
    """
    n = len(window_scores_list)
    if n == 0:
        return {
            "n_positive": 0,
            "top1_window_accuracy": 0.0,
            "top3_window_accuracy": 0.0,
            "top5_window_accuracy": 0.0,
            "exact_start_accuracy": 0.0,
            "window_mae": 0.0,
            "mean_start_rank": 0.0,
            "median_start_rank": 0.0,
            "mean_true_window_score": 0.0,
            "mean_background_window_score": 0.0,
            "score_margin_true_minus_bg": 0.0,
        }

    top1 = 0
    top3 = 0
    top5 = 0
    maes: list[int] = []
    ranks: list[int] = []
    true_scores: list[float] = []
    bg_scores: list[float] = []

    for scores, ts, w in zip(window_scores_list, true_starts, motif_lengths):
        expected_len = seq_length - int(w) + 1
        arr = np.asarray(scores, dtype=np.float64)
        if arr.shape != (expected_len,):
            raise ValueError(
                f"Candidate window score length {arr.shape} != expected ({expected_len},)."
            )
        if not (0 <= int(ts) < expected_len):
            raise ValueError(f"true_start={ts} out of valid window range [0, {expected_len - 1}].")

        order = np.argsort(-arr, kind="mergesort")
        pred_start = int(order[0])
        rank = int(np.where(order == int(ts))[0][0]) + 1  # 1-based rank

        if rank == 1:
            top1 += 1
        if rank <= 3:
            top3 += 1
        if rank <= 5:
            top5 += 1
        maes.append(abs(pred_start - int(ts)))
        ranks.append(rank)
        true_scores.append(float(arr[int(ts)]))

        # Non-overlapping background windows
        bg_mask = np.ones(expected_len, dtype=bool)
        lo = max(0, int(ts) - int(w) + 1)
        hi = min(expected_len, int(ts) + int(w))
        bg_mask[lo:hi] = False
        if np.any(bg_mask):
            bg_scores.append(float(arr[bg_mask].mean()))

    mean_true = float(np.mean(true_scores))
    mean_bg = float(np.mean(bg_scores)) if bg_scores else 0.0
    return {
        "n_positive": int(n),
        "top1_window_accuracy": round(top1 / n, 4),
        "top3_window_accuracy": round(top3 / n, 4),
        "top5_window_accuracy": round(top5 / n, 4),
        "exact_start_accuracy": round(top1 / n, 4),
        "window_mae": round(float(np.mean(maes)), 3),
        "mean_start_rank": round(float(np.mean(ranks)), 3),
        "median_start_rank": round(float(np.median(ranks)), 3),
        "mean_true_window_score": round(mean_true, 4),
        "mean_background_window_score": round(mean_bg, 4),
        "score_margin_true_minus_bg": round(mean_true - mean_bg, 4),
    }
