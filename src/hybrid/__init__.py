"""Stage 6 — M6 Hybrid Transformer-Guided Gibbs Sampling package."""

from src.hybrid.transformer_guided_gibbs import (
    DEFAULT_M6_CHECKPOINT,
    extract_transformer_priors,
    transformer_guided_gibbs,
)

__all__ = [
    "DEFAULT_M6_CHECKPOINT",
    "extract_transformer_priors",
    "transformer_guided_gibbs",
]
