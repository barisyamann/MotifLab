"""Targeted scientific audit unit tests verifying key MotifLab invariants."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dna_utils import reverse_complement
from src.hybrid.transformer_guided_gibbs import DEFAULT_M6_CHECKPOINT
from src.models.transformer import load_transformer_checkpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_no_prohibited_ready_made_transformer_apis_in_src():
    prohibited = {
        "Transformer",
        "TransformerEncoder",
        "TransformerEncoderLayer",
        "MultiheadAttention",
        "scaled_dot_product_attention",
        "from_pretrained",
    }
    for py_file in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in prohibited, f"Prohibited API {node.attr} in {py_file}"
            elif isinstance(node, ast.Name):
                assert node.id not in prohibited, f"Prohibited symbol {node.id} in {py_file}"


def test_zero_cross_split_exact_and_rc_leakage_core_splits():
    train_s = set(pd.read_csv(PROJECT_ROOT / "data/synthetic/synthetic_dataset_train.csv")["Sequence"].str.upper())
    val_s = set(pd.read_csv(PROJECT_ROOT / "data/synthetic/synthetic_dataset_val.csv")["Sequence"].str.upper())
    test_s = set(pd.read_csv(PROJECT_ROOT / "data/synthetic/synthetic_dataset_test.csv")["Sequence"].str.upper())
    enc_s = set(pd.read_csv(PROJECT_ROOT / "data/encode/encode_dataset.csv")["Sequence"].str.upper())

    for a, b in [(train_s, val_s), (train_s, test_s), (val_s, test_s), (enc_s, train_s), (enc_s, val_s), (enc_s, test_s)]:
        rc_b = {reverse_complement(s) for s in b}
        assert len(a & b) == 0
        assert len(a & rc_b) == 0


def test_v10_checkpoint_exact_rc_symmetry_and_param_count():
    model, _ = load_transformer_checkpoint(DEFAULT_M6_CHECKPOINT, device="cpu")
    model.eval()
    assert sum(p.numel() for p in model.parameters()) == 452046
    x = torch.randint(0, 4, (4, 128))
    rc_map = torch.tensor([3, 2, 1, 0, 4], dtype=torch.long)
    x_rc = torch.flip(rc_map[x], dims=[1])
    with torch.no_grad():
        o1 = model.forward_outputs(x)
        o2 = model.forward_outputs(x_rc)
    assert float((o1["seg_logits"] - torch.flip(o2["seg_logits"], dims=[1])).abs().max()) < 1e-5
    assert float((o1["start_logits"] - torch.flip(o2["end_logits"], dims=[1])).abs().max()) < 1e-5
    assert float((o1["presence_logits"] - o2["presence_logits"]).abs().max()) < 1e-5


def test_audit_artifacts_exist_and_valid_json():
    required_json = [
        PROJECT_ROOT / "results/audit/dataset_integrity.json",
        PROJECT_ROOT / "results/audit/model_integrity.json",
        PROJECT_ROOT / "results/audit/statistical_analysis.json",
    ]
    for p in required_json:
        assert p.exists(), f"Missing audit JSON: {p}"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0
