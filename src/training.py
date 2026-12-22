"""Train and evaluate the Transformer.

A training step predicts motifs, computes the loss, backpropagates and updates
weights. Validation selects the best checkpoint and controls early stopping.
The saved training state also supports resuming interrupted experiments.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.config import CHECKPOINTS_DIR, RANDOM_SEED, TRANSFORMER_RESULTS_DIR, set_random_seed
from src.dna_utils import reverse_complement
from src.evaluation import (
    base_level_metrics,
    evaluate_localization,
    evaluate_window_ranking,
    synchronize_device,
)
from src.models.structured_decoder import (
    build_interval_indicator_matrix,
    compute_structured_consistency_loss,
)
from src.models.tokenization import encode_centered_kmers_numpy
from src.models.transformer import MotifTransformerEncoder, score_candidate_windows
from src.torch_dataset import MotifSequenceDataset, compute_pos_weight


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum()
    denom = probs.sum() + targets.sum()
    return 1.0 - (2.0 * inter + eps) / (denom + eps)


def compute_dataset_hash(dataset: MotifSequenceDataset) -> str:
    """Compute a deterministic SHA-256 hash of a MotifSequenceDataset's sequences & masks."""
    h = hashlib.sha256()
    h.update(dataset.encoded_sequences.tobytes())
    h.update(dataset._masks_array.tobytes())
    return h.hexdigest()


def _capture_rng_state(device: torch.device) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Write checkpoint atomically via temporary file + rename so crashes never corrupt it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _resolve_amp_dtype(device: torch.device, use_amp: bool) -> tuple[bool, torch.dtype]:
    if not use_amp or device.type != "cuda" or not torch.cuda.is_available():
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


def _compute_batch_losses(
    model: MotifTransformerEncoder,
    out: dict[str, Any],
    batch: dict[str, Any],
    seg_criterion: nn.Module,
    device: torch.device,
    seg_loss_type: str = "weighted_bce",
    start_criterion: nn.Module | None = None,
    start_loss_weight: float = 0.5,
    pos_ce_criterion: nn.Module | None = None,
    presence_criterion: nn.Module | None = None,
    consistency_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    structured_weights: tuple[float, float, float, float, float] = (1.0, 1.0, 0.5, 0.5, 0.2),
    non_blocking: bool = False,
) -> dict[str, torch.Tensor | float]:
    masks = batch["mask"].to(device, non_blocking=non_blocking)
    seg_bce = seg_criterion(out["seg_logits"], masks)
    if seg_loss_type == "weighted_bce_dice":
        seg_loss = seg_bce + 0.5 * soft_dice_loss(out["seg_logits"], masks)
    else:
        seg_loss = seg_bce

    if model.use_structured_heads:
        assert pos_ce_criterion is not None and presence_criterion is not None
        assert consistency_tensors is not None
        w_seg, w_st, w_end, w_pres, w_cons = structured_weights
        st_tgt = batch["start_pos_target"].to(device, non_blocking=non_blocking)
        end_tgt = batch["end_pos_target"].to(device, non_blocking=non_blocking)
        pres_tgt = batch["presence_target"].to(device, non_blocking=non_blocking)

        has_pos = bool((st_tgt >= 0).any().item())
        if has_pos:
            start_loss = pos_ce_criterion(out["start_logits"], st_tgt)
            end_loss = pos_ce_criterion(out["end_logits"], end_tgt)
        else:
            start_loss = torch.zeros((), device=device)
            end_loss = torch.zeros((), device=device)

        pres_loss = presence_criterion(out["presence_logits"], pres_tgt)
        starts_t, last_t, ind_t = consistency_tensors
        cons_loss = compute_structured_consistency_loss(
            out["seg_logits"].float(),
            out["start_logits"].float(),
            out["end_logits"].float(),
            out["presence_logits"].float(),
            starts_t,
            last_t,
            ind_t,
        )
        total = (
            w_seg * seg_loss
            + w_st * start_loss
            + w_end * end_loss
            + w_pres * pres_loss
            + w_cons * cons_loss
        )
        return {
            "total": total,
            "seg_bce": float(seg_bce.item()),
            "start": float(start_loss.item()),
            "end": float(end_loss.item()),
            "presence": float(pres_loss.item()),
            "consistency": float(cons_loss.item()),
        }

    if model.use_start_head and start_criterion is not None:
        start_targets = batch["start_target"].to(device, non_blocking=non_blocking)
        start_loss = start_criterion(out["start_logits"], start_targets)
        total = seg_loss + float(start_loss_weight) * start_loss
        return {
            "total": total,
            "seg_bce": float(seg_bce.item()),
            "start": float(start_loss.item()),
            "end": 0.0,
            "presence": 0.0,
            "consistency": 0.0,
        }

    return {
        "total": seg_loss,
        "seg_bce": float(seg_bce.item()),
        "start": 0.0,
        "end": 0.0,
        "presence": 0.0,
        "consistency": 0.0,
    }


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_fraction: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: MotifTransformerEncoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    seg_criterion: nn.Module,
    device: torch.device,
    grad_clip_norm: float = 1.0,
    seg_loss_type: str = "weighted_bce",
    start_criterion: nn.Module | None = None,
    start_loss_weight: float = 0.5,
    pos_ce_criterion: nn.Module | None = None,
    presence_criterion: nn.Module | None = None,
    consistency_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float | int]:
    model.train()
    sums = {"total": 0.0, "seg_bce": 0.0, "start": 0.0, "end": 0.0, "presence": 0.0, "consistency": 0.0}
    n_samples = 0
    steps = 0
    non_blocking = device.type == "cuda"

    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model.forward_outputs(tokens, return_attention=False)
            losses = _compute_batch_losses(
                model,
                out,
                batch,
                seg_criterion,
                device,
                seg_loss_type=seg_loss_type,
                start_criterion=start_criterion,
                start_loss_weight=start_loss_weight,
                pos_ce_criterion=pos_ce_criterion,
                presence_criterion=presence_criterion,
                consistency_tensors=consistency_tensors,
                non_blocking=non_blocking,
            )
            total_t = losses["total"]
            assert isinstance(total_t, torch.Tensor)

        if not torch.isfinite(total_t):
            raise FloatingPointError(f"Non-finite training loss detected: {total_t.item()}")

        if scaler is not None and scaler.is_enabled():
            scaler.scale(total_t).backward()
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_t.backward()
            if grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        bs = tokens.size(0)
        sums["total"] += float(total_t.item()) * bs
        for k in ("seg_bce", "start", "end", "presence", "consistency"):
            sums[k] += float(losses[k]) * bs
        n_samples += bs
        steps += 1

    denom = max(1, n_samples)
    return {
        "train_loss": sums["total"] / denom,
        "train_seg_loss": sums["seg_bce"] / denom,
        "train_start_loss": sums["start"] / denom,
        "train_end_loss": sums["end"] / denom,
        "train_presence_loss": sums["presence"] / denom,
        "train_consistency_loss": sums["consistency"] / denom,
        "steps": steps,
    }


@torch.no_grad()
def evaluate_epoch(
    model: MotifTransformerEncoder,
    loader: DataLoader,
    seg_criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    seg_loss_type: str = "weighted_bce",
    start_criterion: nn.Module | None = None,
    start_loss_weight: float = 0.5,
    pos_ce_criterion: nn.Module | None = None,
    presence_criterion: nn.Module | None = None,
    consistency_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    model.eval()
    sums = {"total": 0.0, "seg_bce": 0.0, "start": 0.0, "end": 0.0, "presence": 0.0, "consistency": 0.0}
    n_samples = 0
    non_blocking = device.type == "cuda"

    all_probs: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    all_start_logits: list[np.ndarray] = []
    all_starts: list[int] = []
    all_mlens: list[int] = []
    all_is_pos: list[bool] = []

    synchronize_device(device)
    t0 = time.perf_counter()
    for batch in loader:
        tokens = batch["tokens"].to(device, non_blocking=non_blocking)
        masks = batch["mask"].to(device, non_blocking=non_blocking)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model.forward_outputs(tokens, return_attention=False)
            losses = _compute_batch_losses(
                model,
                out,
                batch,
                seg_criterion,
                device,
                seg_loss_type=seg_loss_type,
                start_criterion=start_criterion,
                start_loss_weight=start_loss_weight,
                pos_ce_criterion=pos_ce_criterion,
                presence_criterion=presence_criterion,
                consistency_tensors=consistency_tensors,
                non_blocking=non_blocking,
            )
        bs = tokens.size(0)
        sums["total"] += float(losses["total"].item()) * bs
        for k in ("seg_bce", "start", "end", "presence", "consistency"):
            sums[k] += float(losses[k]) * bs
        n_samples += bs

        all_probs.append(torch.sigmoid(out["seg_logits"].float()).detach().cpu().numpy())
        all_masks.append(masks.detach().cpu().numpy())
        if "start_logits" in out:
            all_start_logits.append(out["start_logits"].float().detach().cpu().numpy())
        all_starts.extend([int(v) for v in batch["motif_start"]])
        all_mlens.extend([int(v) for v in batch["motif_length"]])
        all_is_pos.extend([bool(v) for v in batch["is_positive"]])

    synchronize_device(device)
    inference_time = time.perf_counter() - t0

    probs = np.concatenate(all_probs, axis=0)
    true_masks = (np.concatenate(all_masks, axis=0) > 0.5).astype(np.int8)
    pred_masks = (probs >= float(threshold)).astype(np.int8)
    metrics = base_level_metrics(true_masks, pred_masks)
    loc = evaluate_localization(true_masks, pred_masks)

    pos_idx = [i for i, pos in enumerate(all_is_pos) if pos and all_mlens[i] > 0]
    pos_starts = [all_starts[i] for i in pos_idx]
    pos_mlens = [all_mlens[i] for i in pos_idx]

    pos_win_scores = [score_candidate_windows(probs[i], all_mlens[i]) for i in pos_idx]
    win_rank = evaluate_window_ranking(pos_win_scores, pos_starts, pos_mlens, seq_length=probs.shape[1])

    val_direct_start_top1 = 0.0
    if all_start_logits:
        st_arr = np.concatenate(all_start_logits, axis=0)
        st_scores = [st_arr[i, : probs.shape[1] - all_mlens[i] + 1] for i in pos_idx]
        st_rank = evaluate_window_ranking(st_scores, pos_starts, pos_mlens, seq_length=probs.shape[1])
        val_direct_start_top1 = float(st_rank["top1_window_accuracy"])

    denom = max(1, n_samples)
    return {
        "val_loss": sums["total"] / denom,
        "val_seg_loss": sums["seg_bce"] / denom,
        "val_start_loss": sums["start"] / denom,
        "val_end_loss": sums["end"] / denom,
        "val_presence_loss": sums["presence"] / denom,
        "val_consistency_loss": sums["consistency"] / denom,
        "val_precision": float(metrics["precision"]),
        "val_recall": float(metrics["recall"]),
        "val_f1": float(metrics["f1"]),
        "val_iou": float(metrics["iou"]),
        "val_mean_pos_iou": float(loc["positive_localization"]["mean_localization_iou"])
        if loc["positive_localization"] is not None
        else 0.0,
        "val_top1_window_acc": float(win_rank["top1_window_accuracy"]),
        "val_direct_start_top1": val_direct_start_top1,
        "val_window_mae": float(win_rank["window_mae"]),
        "inference_time_s": inference_time,
        "probabilities": probs,
        "true_masks": true_masks,
        "pred_masks": pred_masks,
        "localization": loc,
    }


def _collect_seen_5mers(train_dataset: MotifSequenceDataset) -> set[int]:
    seen: set[int] = set()
    for seq in train_dataset.sequences:
        seen.update(encode_centered_kmers_numpy(seq, 5).tolist())
        if train_dataset.augment_rc:
            seen.update(encode_centered_kmers_numpy(reverse_complement(seq), 5).tolist())
    return seen


def run_smoke_test(
    model_config: dict[str, Any],
    train_loader: DataLoader,
    pos_weight: float,
    device: torch.device,
    num_batches: int = 2,
    lr: float = 1e-3,
    seed: int = RANDOM_SEED,
    use_amp: bool = True,
) -> dict[str, Any]:
    set_random_seed(seed)
    amp_enabled, amp_dtype = _resolve_amp_dtype(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    model = MotifTransformerEncoder(**model_config).to(device)
    seg_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    start_criterion = nn.CrossEntropyLoss() if model.use_start_head else None
    pos_ce_criterion = nn.CrossEntropyLoss(ignore_index=-100) if model.use_structured_heads else None
    presence_criterion = nn.BCEWithLogitsLoss() if model.use_structured_heads else None
    cons_tensors = (
        build_interval_indicator_matrix(model.seq_length, device=device)
        if model.use_structured_heads
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    batch_losses: list[float] = []
    max_grad_norm = 0.0
    synchronize_device(device)
    t0 = time.perf_counter()

    model.train()
    for b_idx, batch in enumerate(train_loader):
        if b_idx >= num_batches:
            break
        tokens = batch["tokens"].to(device, non_blocking=(device.type == "cuda"))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model.forward_outputs(tokens, return_attention=False)
            losses = _compute_batch_losses(
                model, out, batch, seg_criterion, device,
                start_criterion=start_criterion,
                pos_ce_criterion=pos_ce_criterion,
                presence_criterion=presence_criterion,
                consistency_tensors=cons_tensors,
            )
            loss = losses["total"]
            assert isinstance(loss, torch.Tensor)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    raise RuntimeError("Non-finite gradient detected during smoke test.")
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            optimizer.step()

        max_grad_norm = max(max_grad_norm, grad_norm)
        batch_losses.append(round(float(loss.item()), 6))

    synchronize_device(device)
    elapsed = time.perf_counter() - t0
    return {
        "passed": len(batch_losses) == num_batches and all(np.isfinite(batch_losses)),
        "num_batches": len(batch_losses),
        "batch_losses": batch_losses,
        "max_grad_norm": round(max_grad_norm, 4),
        "amp_enabled": amp_enabled,
        "amp_dtype": str(amp_dtype),
        "runtime_s": round(elapsed, 4),
    }


def run_overfit_test(
    model_config: dict[str, Any],
    train_dataset: MotifSequenceDataset,
    pos_weight: float,
    device: torch.device,
    subset_size: int = 8,
    steps: int = 400,
    lr: float = 1e-2,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    set_random_seed(seed)
    pos_indices = [i for i, p in enumerate(train_dataset.is_positive) if p][:subset_size]
    clean_ds = MotifSequenceDataset(
        df=train_dataset.df.iloc[pos_indices].reset_index(drop=True),
        augment_rc=False, rc_prob=0.0, seed=seed,
    )
    loader = DataLoader(clean_ds, batch_size=len(clean_ds), shuffle=False)
    batch = next(iter(loader))
    tokens = batch["tokens"].to(device)
    masks = batch["mask"].to(device)

    cfg = dict(model_config)
    cfg["dropout"] = 0.0
    model = MotifTransformerEncoder(**cfg).to(device)
    seg_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    start_criterion = nn.CrossEntropyLoss() if model.use_start_head else None
    pos_ce_criterion = nn.CrossEntropyLoss(ignore_index=-100) if model.use_structured_heads else None
    presence_criterion = nn.BCEWithLogitsLoss() if model.use_structured_heads else None
    cons_tensors = (
        build_interval_indicator_matrix(model.seq_length, device=device)
        if model.use_structured_heads
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    synchronize_device(device)
    t0 = time.perf_counter()
    initial_loss = 0.0
    final_loss = 0.0
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model.forward_outputs(tokens, return_attention=False)
        losses = _compute_batch_losses(
            model, out, batch, seg_criterion, device,
            start_criterion=start_criterion,
            pos_ce_criterion=pos_ce_criterion,
            presence_criterion=presence_criterion,
            consistency_tensors=cons_tensors,
        )
        loss = losses["total"]
        assert isinstance(loss, torch.Tensor)
        if step == 0:
            initial_loss = float(loss.item())
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        out = model.forward_outputs(tokens, return_attention=False)
        probs = torch.sigmoid(out["seg_logits"]).detach().cpu().numpy()
    true_m = (masks.detach().cpu().numpy() > 0.5).astype(np.int8)
    pred_m = (probs >= 0.5).astype(np.int8)
    m = base_level_metrics(true_m, pred_m)

    synchronize_device(device)
    elapsed = time.perf_counter() - t0
    return {
        "passed": bool(final_loss < initial_loss * 0.25 and m["f1"] >= 0.85),
        "subset_size": len(clean_ds),
        "steps": int(steps),
        "initial_loss": round(initial_loss, 6),
        "final_loss": round(final_loss, 6),
        "final_f1": round(float(m["f1"]), 4),
        "final_iou": round(float(m["iou"]), 4),
        "runtime_s": round(elapsed, 4),
    }


def _curriculum_subset(
    train_dataset: MotifSequenceDataset,
    epoch: int,
    max_epochs: int,
) -> Subset | MotifSequenceDataset:
    frac = epoch / float(max(1, max_epochs))
    if frac <= 0.20:
        max_rate = 0.10
    elif frac <= 0.40:
        max_rate = 0.20
    else:
        return train_dataset
    indices = [
        i
        for i, (is_pos, rate) in enumerate(
            zip(train_dataset.is_positive, train_dataset.mutation_rates)
        )
        if (not is_pos) or (rate <= max_rate + 1e-9)
    ]
    return Subset(train_dataset, indices)


def train_transformer(
    train_dataset: MotifSequenceDataset,
    val_dataset: MotifSequenceDataset,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    device: torch.device,
    checkpoint_path: str | Path = CHECKPOINTS_DIR / "transformer_best.pt",
    results_dir: str | Path = TRANSFORMER_RESULTS_DIR,
    last_checkpoint_path: str | Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train ``MotifTransformerEncoder`` with optional CUDA AMP and full-state resume support."""
    seed = int(training_config.get("seed", RANDOM_SEED))
    batch_size = int(training_config.get("batch_size", 64))
    max_epochs = int(training_config.get("max_epochs", 80))
    lr = float(training_config.get("learning_rate", 1e-3))
    weight_decay = float(training_config.get("weight_decay", 1e-4))
    patience = int(training_config.get("early_stopping_patience", 10))
    grad_clip = float(training_config.get("grad_clip_norm", 1.0))
    eval_threshold = float(training_config.get("epoch_eval_threshold", 0.5))
    start_loss_weight = float(training_config.get("start_loss_weight", 0.5))
    seg_loss_type = str(training_config.get("seg_loss_type", "weighted_bce"))
    lr_scheduler_type = str(training_config.get("lr_scheduler", "none"))
    curriculum = bool(training_config.get("curriculum_learning", False))
    use_amp = bool(training_config.get("use_amp", device.type == "cuda"))
    num_workers = int(training_config.get("num_workers", 2 if device.type == "cuda" else 0))
    checkpoint_metric = str(training_config.get("checkpoint_metric", "val_seg_loss"))
    if checkpoint_metric not in {
        "val_seg_loss", "val_loss", "val_f1", "val_top1_window_acc", "val_direct_start_top1",
    }:
        raise ValueError(f"Unsupported checkpoint_metric: {checkpoint_metric!r}")

    ckpt_path = Path(checkpoint_path)
    last_ckpt_path = Path(last_checkpoint_path) if last_checkpoint_path is not None else ckpt_path.with_name("transformer_last.pt")
    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    dataset_hash = compute_dataset_hash(train_dataset)
    amp_enabled, amp_dtype = _resolve_amp_dtype(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))
    pin_mem = device.type == "cuda"

    set_random_seed(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_mem, num_workers=num_workers)

    pos_weight, pos_bases, neg_bases = compute_pos_weight(train_dataset)
    model = MotifTransformerEncoder(**model_config).to(device)
    if model.tokenization == "1mer_3mer_5mer" and model.use_5mer_unk_fallback:
        model.set_seen_5mer_ids(sorted(_collect_seen_5mers(train_dataset)))

    param_count = model.count_parameters(trainable_only=True)
    seg_criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    start_criterion = nn.CrossEntropyLoss() if model.use_start_head else None
    pos_ce_criterion = nn.CrossEntropyLoss(ignore_index=-100) if model.use_structured_heads else None
    presence_criterion = nn.BCEWithLogitsLoss() if model.use_structured_heads else None
    cons_tensors = (
        build_interval_indicator_matrix(model.seq_length, device=device)
        if model.use_structured_heads
        else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, (len(train_dataset) + batch_size - 1) // batch_size)
    scheduler = (
        _make_warmup_cosine_scheduler(optimizer, total_steps=max_epochs * steps_per_epoch)
        if lr_scheduler_type == "warmup_cosine"
        else None
    )

    history: list[dict[str, Any]] = []
    start_epoch = 1
    global_step = 0
    best_val_f1 = -1.0
    best_val_seg_loss = float("inf")
    best_val_top1 = -1.0
    best_val_direct_top1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    prior_duration = 0.0

    # Resume from last checkpoint if requested and present
    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        if state.get("completed", False) and ckpt_path.exists():
            cfg_path = res_dir / "training_config.json"
            cfg_payload = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
            return {
                "config": cfg_payload,
                "history": state.get("history", []),
                "checkpoint_path": str(ckpt_path),
                "resumed_completed": True,
            }
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None and state.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        if scaler.is_enabled() and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["current_epoch"]) + 1
        global_step = int(state.get("global_step", 0))
        best_val_f1 = float(state.get("best_val_f1", -1.0))
        best_val_seg_loss = float(state.get("best_val_seg_loss", float("inf")))
        best_val_top1 = float(state.get("best_val_top1_window_acc", -1.0))
        best_val_direct_top1 = float(state.get("best_val_direct_start_top1", -1.0))
        best_epoch = int(state.get("best_epoch", 0))
        epochs_no_improve = int(state.get("epochs_no_improve", 0))
        history = list(state.get("history", []))
        prior_duration = float(state.get("elapsed_training_s", 0.0))
        if "rng_state" in state:
            _restore_rng_state(state["rng_state"], device)

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    synchronize_device(device)
    total_t0 = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        synchronize_device(device)
        ep_t0 = time.perf_counter()

        active_ds = _curriculum_subset(train_dataset, epoch, max_epochs) if curriculum else train_dataset
        train_loader = DataLoader(
            active_ds, batch_size=batch_size, shuffle=True, generator=g,
            pin_memory=pin_mem, num_workers=num_workers,
        )

        tr_out = train_one_epoch(
            model, train_loader, optimizer, seg_criterion, device,
            grad_clip_norm=grad_clip, seg_loss_type=seg_loss_type,
            start_criterion=start_criterion, start_loss_weight=start_loss_weight,
            pos_ce_criterion=pos_ce_criterion, presence_criterion=presence_criterion,
            consistency_tensors=cons_tensors, scheduler=scheduler,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype, scaler=scaler,
        )
        global_step += int(tr_out["steps"])

        val_out = evaluate_epoch(
            model, val_loader, seg_criterion, device,
            threshold=eval_threshold, seg_loss_type=seg_loss_type,
            start_criterion=start_criterion, start_loss_weight=start_loss_weight,
            pos_ce_criterion=pos_ce_criterion, presence_criterion=presence_criterion,
            consistency_tensors=cons_tensors, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )

        synchronize_device(device)
        ep_duration = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "train_loss": round(float(tr_out["train_loss"]), 6),
            "train_seg_loss": round(float(tr_out["train_seg_loss"]), 6),
            "train_start_loss": round(float(tr_out["train_start_loss"]), 6),
            "train_end_loss": round(float(tr_out["train_end_loss"]), 6),
            "train_presence_loss": round(float(tr_out["train_presence_loss"]), 6),
            "train_consistency_loss": round(float(tr_out["train_consistency_loss"]), 6),
            "val_loss": round(val_out["val_loss"], 6),
            "val_seg_loss": round(val_out["val_seg_loss"], 6),
            "val_start_loss": round(val_out["val_start_loss"], 6),
            "val_end_loss": round(val_out["val_end_loss"], 6),
            "val_presence_loss": round(val_out["val_presence_loss"], 6),
            "val_consistency_loss": round(val_out["val_consistency_loss"], 6),
            "val_precision": round(val_out["val_precision"], 6),
            "val_recall": round(val_out["val_recall"], 6),
            "val_f1": round(val_out["val_f1"], 6),
            "val_iou": round(val_out["val_iou"], 6),
            "val_mean_pos_iou": round(val_out["val_mean_pos_iou"], 6),
            "val_top1_window_acc": round(val_out["val_top1_window_acc"], 6),
            "val_direct_start_top1": round(val_out["val_direct_start_top1"], 6),
            "val_window_mae": round(val_out["val_window_mae"], 4),
            "val_inference_time_s": round(val_out["inference_time_s"], 6),
            "epoch_duration_s": round(ep_duration, 4),
        }
        history.append(row)

        if checkpoint_metric in {"val_seg_loss", "val_loss"}:
            improved = val_out["val_seg_loss"] < best_val_seg_loss - 1e-6
        elif checkpoint_metric == "val_direct_start_top1":
            improved = (val_out["val_direct_start_top1"] > best_val_direct_top1 + 1e-6) or (
                abs(val_out["val_direct_start_top1"] - best_val_direct_top1) <= 1e-6
                and val_out["val_seg_loss"] < best_val_seg_loss
            )
        elif checkpoint_metric == "val_top1_window_acc":
            improved = (val_out["val_top1_window_acc"] > best_val_top1 + 1e-6) or (
                abs(val_out["val_top1_window_acc"] - best_val_top1) <= 1e-6
                and val_out["val_seg_loss"] < best_val_seg_loss
            )
        else:
            improved = (val_out["val_f1"] > best_val_f1 + 1e-6) or (
                abs(val_out["val_f1"] - best_val_f1) <= 1e-6
                and val_out["val_seg_loss"] < best_val_seg_loss
            )

        if improved:
            best_val_f1 = val_out["val_f1"]
            best_val_seg_loss = val_out["val_seg_loss"]
            best_val_top1 = val_out["val_top1_window_acc"]
            best_val_direct_top1 = val_out["val_direct_start_top1"]
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        early_stop_now = epochs_no_improve >= patience
        is_completed = early_stop_now or (epoch == max_epochs)
        elapsed_so_far = prior_duration + (time.perf_counter() - total_t0)

        full_state = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
            "model_config": dict(model.config),
            "training_config": dict(training_config),
            "dataset_hash": dataset_hash,
            "pos_weight": pos_weight,
            "seed": seed,
            "current_epoch": epoch,
            "global_step": global_step,
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
            "best_val_loss": val_out["val_loss"],
            "best_val_seg_loss": best_val_seg_loss,
            "best_val_iou": val_out["val_iou"],
            "best_val_top1_window_acc": best_val_top1,
            "best_val_direct_start_top1": best_val_direct_top1,
            "epochs_no_improve": epochs_no_improve,
            "history": history,
            "rng_state": _capture_rng_state(device),
            "epoch_eval_threshold": eval_threshold,
            "trainable_parameters": param_count,
            "device_trained": str(device),
            "elapsed_training_s": elapsed_so_far,
            "completed": is_completed,
        }

        if improved:
            _atomic_torch_save(full_state, ckpt_path)
        _atomic_torch_save(full_state, last_ckpt_path)

        # Persist history CSV after every epoch for Colab crash safety
        pd.DataFrame(history).to_csv(res_dir / "training_history.csv", index=False)

        if early_stop_now:
            break

    synchronize_device(device)
    total_duration = prior_duration + (time.perf_counter() - total_t0)
    peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    config_payload = {
        "model_config": dict(model.config),
        "training_config": dict(training_config),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "amp_dtype": str(amp_dtype),
        "peak_gpu_memory_mb": peak_gpu_mb,
        "trainable_parameters": param_count,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "dataset_hash": dataset_hash,
        "train_positive_bases": pos_bases,
        "train_negative_bases": neg_bases,
        "pos_weight": round(pos_weight, 6),
        "checkpoint_selection_criterion": checkpoint_metric,
        "best_epoch": best_epoch,
        "global_step": global_step,
        "best_val_seg_loss": round(best_val_seg_loss, 6),
        "best_val_f1": round(best_val_f1, 6),
        "best_val_top1_window_acc": round(best_val_top1, 6),
        "best_val_direct_start_top1": round(best_val_direct_top1, 6),
        "epochs_completed": len(history),
        "early_stopped": epochs_no_improve >= patience,
        "total_training_duration_s": round(total_duration, 4),
        "checkpoint_path": str(ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
    }
    (res_dir / "training_config.json").write_text(
        json.dumps(config_payload, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "config": config_payload,
        "history": history,
        "checkpoint_path": str(ckpt_path),
        "last_checkpoint_path": str(last_ckpt_path),
    }


__all__ = [
    "compute_dataset_hash",
    "evaluate_epoch",
    "run_overfit_test",
    "run_smoke_test",
    "soft_dice_loss",
    "train_one_epoch",
    "train_transformer",
]
